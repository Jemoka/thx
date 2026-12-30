"""Read tokens directly from the input to a grouped projection."""

from collections.abc import Iterable, Mapping
from typing import Any, cast

from flax.linen.spmd import with_logical_constraint
import jax
import jax.numpy as jnp
from jax.extend import core

from theseus.model.axes import Axes, get_mesh_axes_for
from theseus.model.flextape import FlexTape
from theseus.model.moe.kernels import PermuteProject
from theseus.model.moe.ragged_vmap import Split
from theseus.model.moe.ragged_vmap.linen import Placement
from theseus.registry import flextape
from .batched_projection import BatchedProjection
from .ragged_dot import GroupedMatmul


@flextape("permute_project")
class PermutedMatmul(FlexTape):
    """Match a token lookup immediately followed by a ragged dot.

    Each entry of token_ids selects one input row. For example,
    ``ragged_dot(x[token_ids], weights, counts)`` with IDs [1, 0, 1]
    projects token 1 twice. Its gradient sums both contributions.
    """

    NICE = -1  # Match the gather before the standalone ragged dot.

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Look for rows gathered from one input matrix before projection.

        Args:
            producers: Operations indexed by their output variables.

        Yields:
            The input matrix, weights, group counts and token IDs.
        """
        for entry in BatchedProjection.match_inputs(producers, jax.lax.gather_p):
            yield (
                entry.buffer,
                entry.weights,
                entry.counts,
                entry.order,
                entry.order.aval.update(dtype=jnp.bool_),
            )

        for eq in producers.values():
            if eq.primitive.name != "ragged_dot_general":
                continue
            if not isinstance(eq.invars[0], core.Var):
                continue
            gather = producers.get(eq.invars[0])
            if gather is None or gather.primitive is not jax.lax.gather_p:
                continue
            x = gather.invars[0].aval
            if not isinstance(x, jax.core.ShapedArray) or x.ndim != 2 or not x.shape[0]:
                continue
            for rows, weights, counts in GroupedMatmul.match_inputs(
                {eq.outvars[0]: eq}
            ):
                if x.shape[1] == rows.shape[1]:
                    yield (
                        x,
                        weights,
                        counts,
                        counts.update(shape=(rows.shape[0],)),
                    )

    @staticmethod
    def match(
        x: jax.Array,
        weights: jax.Array,
        counts: jax.Array,
        token_ids: jax.Array,
        valid: jax.Array | None = None,
    ) -> jax.Array:
        """Gather each selected row and project it with its group's matrix.

        Args:
            x: Inputs [tokens, inputs], optionally batched by sender.
            weights: Matrices shaped [groups, inputs, outputs].
            counts: Group sizes, one vector per sender for batched inputs.
            token_ids: Local token indices, or a permutation of flattened
                token choices for each sender in a batch.
            valid: For a batch, True keeps a packed row [senders, assignments].

        Returns:
            Rows [assignments, outputs] with the same sender axes as x.
        """
        if valid is None:
            return jax.lax.ragged_dot(x[token_ids], weights, counts)

        indices = token_ids // (token_ids.shape[1] // x.shape[1])
        packed = PermutedMatmul.gather(x, indices, valid, counts)
        return BatchedProjection.dot(packed, weights, counts)

    @staticmethod
    def gather(
        x: jax.Array, order: jax.Array, valid: jax.Array, counts: jax.Array
    ) -> jax.Array:
        """Read each sender's selected tokens in packed order.

        Args:
            x: Token buffer [senders, tokens, inputs].
            order: Token indices in packed order for each sender.
            valid: True keeps a packed row.
            counts: Group sizes for each sender.

        Returns:
            Packed rows [senders, assignments, inputs].
        """
        placement = Placement(Axes.N_EXPERT.value, Axes.BATCH.value, counts)
        return PermutedMatmul.gather_with_placement(x, order, valid, placement)

    @staticmethod
    def gather_with_placement(
        x: jax.Array, order: jax.Array, valid: jax.Array, placement: Placement
    ) -> jax.Array:
        """Gather tokens in expert order using the ragged map's placement.

        Args:
            x: Token embeddings shaped [senders, tokens, inputs].
            order: Token indices shaped [senders, assignments] in expert
                order. A token can appear once for each of its choices.
            valid: Boolean mask shaped like order. True keeps the token
                and False substitutes a zero row.
            placement: The map's logical axes and group sizes.

        Returns:
            Packed rows shaped [senders, assignments, inputs] with the
            same sharding constraints as the map's input.
        """

        def gather(rows: jax.Array, ids: jax.Array, keep: jax.Array) -> jax.Array:
            return jnp.where(keep[:, None], rows[ids], 0)

        packed = jax.vmap(gather)(x, order, valid)
        packed = with_logical_constraint(
            packed, (Axes.BATCH.value, None, Axes.N_EMBD.value)
        )
        return cast(jax.Array, placement.constrain(Split(0), packed))

    @staticmethod
    def run(
        x: jax.Array,
        weights: jax.Array,
        counts: jax.Array,
        token_ids: jax.Array,
        valid: jax.Array | None = None,
    ) -> jax.Array:
        """Read each selected token as its projection needs it.

        Args:
            x: Inputs [tokens, inputs], optionally batched by sender.
            weights: Matrices shaped [groups, inputs, outputs].
            counts: Group sizes, one vector per sender for batched inputs.
            token_ids: Local token indices, or a permutation of flattened
                token choices for each sender in a batch.
            valid: For a batch, True keeps a packed row [senders, assignments].

        Returns:
            Zero-padded rows [assignments, outputs] with the sender axes of x.
        """
        if valid is None:
            features = get_mesh_axes_for(Axes.N_EMBD_FF.value)
            return GroupedMatmul.project_with_axes(
                (None, features), PermuteProject(), x, weights, counts, token_ids
            )
        # Masked choices read zeros before the dot. Masking only its result
        # would let a NaN input enter the weight gradient as NaN times zero.
        order = jnp.where(valid, token_ids, ~token_ids)
        return BatchedProjection.project(PermuteProject(), x, weights, counts, order)
