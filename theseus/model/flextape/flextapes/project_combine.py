"""Write each grouped projection directly into its unique destination row."""

from collections.abc import Iterable, Mapping
from typing import Any

from flax.linen.spmd import with_logical_constraint
import jax
import jax.numpy as jnp
from jax.extend import core

from theseus.model.axes import Axes, get_mesh_axes_for
from theseus.model.flextape import FlexTape
from theseus.model.moe.kernels import ProjectCombine
from theseus.model.moe.ragged_vmap import Split
from theseus.model.moe.ragged_vmap.linen import Placement
from theseus.registry import flextape
from .batched_projection import BatchedProjection
from .ragged_dot import GroupedMatmul


@flextape("project_combine")
class RestoredMatmul(FlexTape):
    """Restore each projected row to its original position.

    A token that picked two experts appears twice in the final scatter.
    The kernel writes each choice to a separate row. We can then multiply
    by the router scores and add the two rows without conflicting writes.
    """

    NICE = -2

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Look for a unique scatter or a weighted scatter over token choices.

        Args:
            producers: Operations indexed by their results.

        Yields:
            Projection arguments, destinations and any bias or routing weights.
        """
        for output in BatchedProjection.match_inputs(producers, jax.lax.scatter_add_p):
            order, target = output.order, output.buffer
            bias = target.update(shape=(*order.aval.shape, output.weights.shape[2]))
            args = output.rows, output.weights, output.counts, order
            for scores in output.score_types(producers):
                yield (*args, None, scores, target)
                yield (*args, bias, scores, target)

        if not any(
            eq.primitive is jax.lax.scatter_p and eq.params["unique_indices"]
            for eq in producers.values()
        ):
            return
        for x, weights, counts in GroupedMatmul.match_inputs(producers):
            if x.ndim != 2:
                continue
            order = counts.update(shape=(x.shape[0],))
            yield x, weights, counts, order
            yield (
                x,
                weights,
                counts,
                order,
                x.update(shape=(x.shape[0], weights.shape[2])),
            )

    @staticmethod
    def match(
        x: jax.Array,
        weights: jax.Array,
        counts: jax.Array,
        order: jax.Array,
        bias: jax.Array | None = None,
        scores: jax.Array | None = None,
        target: jax.Array | None = None,
    ) -> jax.Array:
        """Restore a projected buffer, optionally after a masked bias addition.

        Args:
            x: Packed rows [assignments, inputs], optionally batched by sender.
            weights: Group matrices [groups, inputs, outputs].
            counts: Group sizes, one vector per sender for batched inputs.
            order: Unique destination per row, including the choice within a token.
            bias: Optional addend in packed order, shaped like the projection.
            scores: Packed router weights [senders, assignments] for a batch.
            target: Initial scatter buffer [senders, tokens, outputs] for a batch.

        Returns:
            One row per assignment, or a weighted sum per token for a batch.
        """
        if target is not None and scores is not None:
            y = BatchedProjection.dot(x, weights, counts)
            if bias is not None:
                y = jax.vmap(RestoredMatmul._add_bias)(y, bias, counts)
            indices = order // (order.shape[1] // target.shape[1])
            return RestoredMatmul.combine(y, indices, counts, scores, target)

        y = jax.lax.ragged_dot(x, weights, counts)
        if bias is not None:
            y = RestoredMatmul._add_bias(y, bias, counts)
        return jnp.zeros_like(y).at[order].set(y, unique_indices=True)

    @staticmethod
    def combine(
        y: jax.Array,
        order: jax.Array,
        counts: jax.Array,
        scores: jax.Array,
        target: jax.Array,
    ) -> jax.Array:
        """Weight and sum packed answers for each sender's tokens.

        Args:
            y: Expert answers [senders, assignments, outputs].
            order: Token indices in packed order for each sender.
            counts: Group sizes for each sender.
            scores: Router weights in packed order.
            target: Initial output [senders, tokens, outputs].

        Returns:
            One weighted answer per token added to target.
        """
        placement = Placement(Axes.N_EXPERT.value, Axes.BATCH.value, counts)
        return RestoredMatmul.combine_with_placement(
            y, order, scores, target, placement
        )

    @staticmethod
    def combine_with_placement(
        y: jax.Array,
        order: jax.Array,
        scores: jax.Array,
        target: jax.Array,
        placement: Placement,
    ) -> jax.Array:
        """Return each expert's weighted answers to the tokens that chose it.

        Args:
            y: Packed answers shaped [senders, assignments, outputs].
            order: Destination token indices shaped [senders, assignments].
            scores: Router weights shaped like order, one per answer.
            target: Initial output shaped [senders, tokens, outputs].
            placement: The map's logical axes and group sizes, used to
                constrain the answers before combining them.

        Returns:
            An array shaped like target with each weighted answer added
            to its token. Repeated token indices contribute once per choice.
        """
        y = placement.constrain(Split(0), y, batched_groups=True)
        y = with_logical_constraint(y, (Axes.BATCH.value, None, Axes.N_EMBD.value))

        def combine(
            rows: jax.Array, ids: jax.Array, scores: jax.Array, output: jax.Array
        ) -> jax.Array:
            return output.at[ids].add(rows * scores[:, None].astype(rows.dtype))

        return jax.vmap(combine)(y, order, scores, target)

    @staticmethod
    def run(
        x: jax.Array,
        weights: jax.Array,
        counts: jax.Array,
        order: jax.Array,
        bias: jax.Array | None = None,
        scores: jax.Array | None = None,
        target: jax.Array | None = None,
    ) -> jax.Array:
        """Write the projection in assignment order and restore any bias separately.

        Args:
            x: Packed rows [assignments, inputs], optionally batched by sender.
            weights: Group matrices [groups, inputs, outputs].
            counts: Group sizes, one vector per sender for batched inputs.
            order: Unique destination per row, including the choice within a token.
            bias: Optional addend in packed order, shaped like the projection.
            scores: Packed router weights [senders, assignments] for a batch.
            target: Initial scatter buffer [senders, tokens, outputs] for a batch.

        Returns:
            One row per assignment, or a weighted sum per token for a batch.
        """
        if target is not None and scores is not None:
            # Restore each choice separately before reducing over choices.
            y = BatchedProjection.project(ProjectCombine(), x, weights, counts, order)
            sender = jnp.arange(len(x))[:, None]
            if bias is not None:
                keep = jnp.arange(x.shape[1]) < counts.sum(axis=1, keepdims=True)
                y = y.at[sender, order].add(
                    jnp.where(keep[..., None], bias, 0), unique_indices=True
                )
            return RestoredMatmul.weight(y, order, scores, target)

        features = get_mesh_axes_for(Axes.N_EMBD_FF.value)
        y = GroupedMatmul.project_with_axes(
            (features, None), ProjectCombine(), x, weights, counts, order
        )
        if bias is None:
            return y
        valid = jnp.arange(len(x)) < counts.sum()
        return y.at[order].add(jnp.where(valid[:, None], bias, 0), unique_indices=True)

    @staticmethod
    def weight(
        y: jax.Array, order: jax.Array, scores: jax.Array, target: jax.Array
    ) -> jax.Array:
        """Apply the original router weights after restoring the choices.

        Args:
            y: Answers [senders, flattened choices, outputs] in token order.
            order: Permutation from packed rows to flattened token choices.
            scores: Router weights in packed order.
            target: Output buffer [senders, tokens, outputs].

        Returns:
            One weighted sum per token added to the output buffer.
        """
        sender = jnp.arange(len(y))[:, None]
        scores = (
            jnp.zeros_like(scores).at[sender, order].set(scores, unique_indices=True)
        )
        weighted = ProjectCombine.weight_answers(y, scores)
        return target + weighted.reshape(*target.shape[:2], -1, target.shape[-1]).sum(
            axis=2
        )

    @staticmethod
    def _add_bias(rows: jax.Array, bias: jax.Array, counts: jax.Array) -> jax.Array:
        """Keep the trailing padding zero after adding per-row bias."""
        mask = jax.lax.broadcast_in_dim(
            jnp.arange(len(rows)) < counts.sum(), rows.shape, (0,)
        )
        return jax.lax.select(mask, rows + bias, jnp.zeros_like(rows))
