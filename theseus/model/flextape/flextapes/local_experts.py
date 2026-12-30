"""Run the operations between two projections on the expert owner.

For example, in ``gelu(x @ up + bias) @ down``, the owner already has
up, bias and down. It needs the token and its group counts. The owner
can look up the bias locally and return just the final answer.

Suppose A chooses experts 2 and 3 on one device and B chooses expert 3.
On GPU the sender sends A and B once each, plus a table with three entries.
The owner reads rows [A, A, B], projects them with groups [1, 2] and
returns two answers. It adds A's two weighted answers before the return.

On TPU the sender writes [A, A, B] into expert order directly and
applies its own scores after the return. Both layouts run the same
projections, token function and first-round checkpoint policy.
"""

from collections.abc import Iterable, Mapping
from dataclasses import replace
from itertools import product
from typing import Any

import jax
import jax.numpy as jnp
from jax.extend import core

from theseus.model.axes import Axes, get_mesh_axes_for
from theseus.model.flextape import FlexTape, slap
from theseus.model.moe.kernels.exchange import ContiguousExchange, IndexedExchange
from theseus.model.moe.kernels.utils import TPU
from theseus.model.moe.ragged_vmap import Split
from theseus.model.moe.ragged_vmap.linen import Placement
from theseus.model.moe.ragged_vmap.program import TokenProgram, group_sizes
from theseus.model.utils import using_chip
from theseus.registry import flextape
from .batched_projection import BatchedProjection
from .permute_project import PermutedMatmul
from .project_combine import RestoredMatmul
from .ragged_dot import GroupedMatmul


# A plain ragged_vmap has no Linen placement. In that case use the
# same model axes as the two standalone projections.
_MODEL_AXES = Axes.N_EXPERT.value, Axes.BATCH.value


@flextape("local_experts")
class LocalExperts(FlexTape):
    """Share one dispatch and return when both boundaries belong to one map.

    Match the packed computation with its original parameters. Run the
    same token program with the owner's groups, then apply the independent
    projection rules to the local dots. Neither boundary needs to know
    which operations or additional parameters the token program uses.
    """

    NICE = -3  # Try sharing before either boundary emits its own exchange.

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Find a mapped token function with supported projections at both ends.

        Args:
            producers: Operations indexed by output variable.

        Yields:
            Token program, inputs, routing data and original expert parameters.
        """
        mesh = jax.sharding.get_abstract_mesh()
        maps = {v: eq for v, eq in producers.items() if eq.primitive is group_sizes}
        # Two maps in the same graph can place their parameters differently.
        # Check each placement once and pair only projections of the same map.
        for placement in dict.fromkeys(eq.params["placement"] for eq in maps.values()):
            axes = placement or _MODEL_AXES
            owners = get_mesh_axes_for(axes[0])
            # A rule for a different layer can name an axis absent here.
            # Only an axis that splits the experts on this mesh needs an exchange.
            if not any(
                name in owners and size > 1 for name, size in mesh.shape.items()
            ):
                continue
            entries = BatchedProjection.match_inputs_for_axes(
                producers, jax.lax.gather_p, *axes
            )
            exits = BatchedProjection.match_inputs_for_axes(
                producers, jax.lax.scatter_add_p, *axes
            )
            for entry, output in product(entries, exits):
                if (
                    entry.counts not in maps
                    or maps[entry.counts].params["placement"] != placement
                    or entry.equation is output.equation
                    or entry.counts is not output.counts
                    or entry.order is not output.order
                    or output.buffer.shape[:2] != entry.buffer.shape[:2]
                ):
                    continue
                marker = maps[entry.counts]
                counts, *args = marker.invars
                inputs = marker.params["inputs"]
                outputs = marker.params["outputs"]
                batches = marker.params["batches"]
                if len(batches) != len(args):
                    continue

                # Any argument can carry the gathered tokens. Rebuilding the
                # marker in match checks the actual operands, including aliases.
                rows = [
                    i
                    for i, axis in enumerate(inputs)
                    if isinstance(axis, Split)
                    and batches[i] == 0
                    and args[i].aval == entry.rows
                ]
                # The weighted scatter consumes one vector per packed row.
                # Other outputs may be scalars, matrices or group statistics.
                answers = [
                    j
                    for j, (axis, value) in enumerate(
                        zip(outputs, marker.params["body"].out_avals, strict=True)
                    )
                    if isinstance(axis, Split)
                    and axis.axis in (0, -2)
                    and value.shape == output.buffer.shape[2:]
                    and value.dtype == output.buffer.dtype
                ]
                for i, j, scores in product(
                    rows, answers, output.score_types(producers)
                ):
                    parameters = args[:i] + args[i + 1 :]
                    literals = tuple(
                        (k, arg)
                        for k, arg in enumerate(parameters)
                        if isinstance(arg, core.Literal)
                    )
                    yield (
                        TokenProgram(
                            **marker.params,
                            row_input=i,
                            row_output=j,
                            literals=literals,
                        ),
                        entry.buffer,
                        counts.aval,
                        entry.order,
                        entry.order.aval.update(dtype=jnp.bool_),
                        scores,
                        output.buffer,
                        *(arg.aval for arg in parameters if isinstance(arg, core.Var)),
                    )

    @staticmethod
    def match(
        token: TokenProgram,
        x: jax.Array,
        counts: jax.Array,
        order: jax.Array,
        valid: jax.Array,
        scores: jax.Array,
        target: jax.Array,
        *params: jax.Array,
    ) -> jax.Array:
        """Match the sender's computation before any rows move.

        Args:
            token: One-token computation recorded by ragged_vmap.
            x: Embeddings [senders, tokens, inputs].
            counts: Row counts [senders, groups].
            order: Permutation from packed rows to each sender's flattened choices.
            valid: True keeps the input at that packed position.
            scores: Router weights in packed order.
            target: Initial output [senders, tokens, outputs].
            *params: Remaining packed, grouped and shared inputs in call order.

        Returns:
            The sender's weighted output for every token.
        """
        choices = order.shape[1] // x.shape[1]
        params = token.restore_parameters(params)
        indices = order // choices
        placement = Placement(*(token.placement or _MODEL_AXES), counts)
        packed = PermutedMatmul.gather_with_placement(x, indices, valid, placement)
        args = list(params)
        args.insert(token.row_input, packed)
        sizes = group_sizes.bind(
            counts,
            *args,
            body=token.body,
            axis_name=token.axis_name,
            inputs=token.inputs,
            outputs=token.outputs,
            batches=token.batches,
            placement=token.placement,
        )
        batches = list(token.batches)
        batches.pop(token.row_input)
        mapped = jax.vmap(
            token,
            in_axes=(0, 0, *batches),
            spmd_axis_name=placement.batch or None,
        )
        y = mapped(sizes, packed, *params)
        return RestoredMatmul.combine_with_placement(
            y, indices, scores, target, placement
        )

    @staticmethod
    def run(
        token: TokenProgram,
        x: jax.Array,
        counts: jax.Array,
        order: jax.Array,
        valid: jax.Array,
        scores: jax.Array,
        target: jax.Array,
        *params: jax.Array,
    ) -> jax.Array:
        """Keep the token function on each expert owner between the two transfers.

        Args:
            token: One-token computation recorded by ragged_vmap.
            x: Embeddings [senders, tokens, inputs].
            counts: Row counts [senders, groups].
            order: Permutation from packed rows to each sender's flattened choices.
            valid: True keeps the input at that packed position.
            scores: Router weights in packed order.
            target: Initial output [senders, tokens, outputs].
            *params: Remaining packed, grouped and shared inputs in call order.

        Returns:
            The original sender's weighted output for every token.
        """
        placement = Placement(*(token.placement or _MODEL_AXES), counts)
        params = token.restore_parameters(params)
        parameters = list(zip(token.inputs, token.batches, strict=True))
        parameters.pop(token.row_input)

        #### one chunk on an expert owner ####

        # A sender-specific parameter can differ on consecutive rows
        # of the same expert, so give the interpreter one copy per row.
        body = replace(
            token,
            inputs=tuple(
                axis if example is None else Split(0)
                for axis, example in zip(token.inputs, token.batches, strict=True)
            ),
        )

        @slap(default=False, tapes=[PermutedMatmul, RestoredMatmul, GroupedMatmul])
        def project(
            rows: jax.Array,
            sizes: jax.Array,
            permutation: tuple[jax.Array, jax.Array] | None,
            positions: jax.Array,
            *weights: jax.Array,
        ) -> jax.Array:
            # A direct transfer already puts the rows in expert order.
            if permutation is None:
                return body(sizes, rows, *weights, positions=positions)
            ids, order = permutation
            y = body(sizes, rows[ids], *weights, positions=positions)
            return jnp.zeros_like(y).at[order].set(y, unique_indices=True)

        #### one exchange for the whole expert function ####

        kernel = ContiguousExchange if using_chip(*TPU) else IndexedExchange
        exchange = kernel(
            project=project,
            answer=token.body.out_avals[token.row_output],
            batch=placement.batch,
            owners=placement.groups,
            parameters=tuple(parameters),
        )
        return target + exchange(x, counts, order, valid, scores, *params)
