"""Run one grouped projection on the devices that own its weights.

For example, if two devices share four experts and a sender has counts
[2, 1, 0, 2], the first device projects rows 0 through 2 and the second
projects rows 3 and 4. Both return their results to the sender. This
leaves the next operation free to use the original batch layout.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import prod
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax.extend import core

from theseus.model.axes import Axes, get_mesh_axes_for
from theseus.model.moe.kernels import PermuteProject, ProjectCombine, RaggedDot
from theseus.model.moe.utils import ExpertExchange
from .ragged_dot import GroupedMatmul


@dataclass(frozen=True)
class BatchedProjection:
    """One possible pairing of a grouped dot with an indexed read or write.

    Rows, weights and buffer describe shapes. The order and batched counts
    identify the actual variables, so two maps with identical shapes can
    still be distinguished.
    """

    rows: Any
    weights: Any
    counts: Any
    order: Any
    buffer: Any
    equation: core.JaxprEqn

    @classmethod
    def match_inputs(
        cls,
        producers: Mapping[core.Var, core.JaxprEqn],
        operation: core.Primitive,
    ) -> Iterable["BatchedProjection"]:
        """Find projections with one batch entry per sending device.

        Args:
            producers: Operations indexed by their output variables.
            operation: Gather at the input or scatter-add at the output.

        Yields:
            Packed rows, weights, counts, the original permutation and
            the shape of the token buffer, followed by the projection equation.
        """
        return cls.match_inputs_for_axes(
            producers, operation, Axes.N_EXPERT.value, Axes.BATCH.value
        )

    @classmethod
    def match_inputs_for_axes(
        cls,
        producers: Mapping[core.Var, core.JaxprEqn],
        operation: core.Primitive,
        group_axis: str | None,
        batch_axis: str | None,
    ) -> Iterable["BatchedProjection"]:
        """Find candidate projections for the axes of one ragged map.

        Args:
            producers: Operations indexed by their output variables.
            operation: A gather for the input or a scatter-add for the output.
            group_axis: Logical axis that distributes the experts, or None
                when every device has all the experts.
            batch_axis: Logical axis that splits tokens among senders,
                or None for a single sender.

        Yields:
            A candidate for each compatible buffer, ragged dot and permutation.
            Each candidate keeps the actual sort result so the matcher can
            check that the projection uses that same permutation.
        """
        if RaggedDot.tile_size() is None:
            return
        buffers = {
            eq.invars[0].aval for eq in producers.values() if eq.primitive is operation
        }
        if not buffers:
            return
        # Repeated token indices are safe only if each flattened choice
        # occurs once. Check the sort body, then bind its exact output.
        orders = defaultdict(list)
        for result, eq in producers.items():
            if eq.params.get("name") != "argsort" or len(eq.invars) != 1:
                continue
            ids = eq.invars[0].aval
            # The permutation indexes the kernel. Even a sort of byte
            # IDs can return 64-bit indices when JAX enables x64.
            if (
                not isinstance(ids, jax.core.ShapedArray)
                or ids.ndim != 2
                or not jnp.issubdtype(ids.dtype, jnp.integer)
                or not isinstance(result.aval, jax.core.ShapedArray)
                or result.aval.dtype != jnp.int32
            ):
                continue
            sort = jax.make_jaxpr(jax.vmap(jnp.argsort))(ids)
            if len(sort.eqns) == 1 and GroupedMatmul.equivalent(sort.eqns[0], eq):
                orders[ids.shape].append(result)
        if not orders:
            return

        for eq, dot, senders, owners in GroupedMatmul.projections_for_axes(
            producers, group_axis, batch_axis
        ):
            if not GroupedMatmul.supports_features(dot):
                continue
            rows, weights, counts = (
                cast(jax.core.ShapedArray, v.aval) for v in dot.invars
            )
            if weights.shape[0] % owners:
                continue
            width = rows.shape[1] if operation is jax.lax.gather_p else weights.shape[2]
            for buffer in buffers:
                if (
                    not isinstance(buffer, jax.core.ShapedArray)
                    or buffer.ndim != 3
                    or buffer.shape[0] != senders
                    or buffer.shape[2] != width
                    or buffer.dtype != rows.dtype
                    or not buffer.shape[1]
                    or rows.shape[0] % buffer.shape[1]
                ):
                    continue
                for order in orders[senders, rows.shape[0]]:
                    yield cls(
                        rows.update(shape=(senders, *rows.shape)),  # type: ignore[no-untyped-call]
                        weights,
                        eq.invars[2]
                        if senders > 1
                        else counts.update(shape=(1, *counts.shape)),  # type: ignore[no-untyped-call]
                        order,
                        buffer,
                        eq,
                    )

    def score_types(
        self, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[jax.core.ShapedArray]:
        """Find possible router score types for this projection.

        Args:
            producers: Operations indexed by their output variables.

        Returns:
            Distinct floating-point array descriptions shaped like the
            permutation, with one score per choice. The matcher checks that
            the scores actually multiply the answers before the scatter.
        """
        return dict.fromkeys(
            v.aval
            for eq in producers.values()
            for v in eq.invars
            if isinstance(v, core.Var)
            and isinstance(v.aval, jax.core.ShapedArray)
            and v.aval.shape == self.order.aval.shape
            and jnp.issubdtype(v.aval.dtype, jnp.floating)
        )

    @staticmethod
    def dot(rows: jax.Array, weights: jax.Array, counts: jax.Array) -> jax.Array:
        """Trace the per-example dot used by the packed interpreter.

        Args:
            rows: Packed rows [senders, assignments, inputs].
            weights: Group matrices [groups, inputs, outputs].
            counts: Group sizes [senders, groups].

        Returns:
            Projected rows [senders, assignments, outputs].
        """
        if len(rows) == 1:
            return jax.lax.ragged_dot(rows[0], weights, counts[0])[None]
        return GroupedMatmul.match(rows, weights, counts)

    @staticmethod
    def routes(sizes: jax.Array, order: jax.Array) -> tuple[jax.Array, ...]:
        """Locate each owner's rows in packed order and in token-choice order.

        Args:
            sizes: Counts [owners, groups per owner] from a single sender.
            order: Permutation from packed rows to flattened token choices.

        Returns:
            The first row per owner, a rotation putting that owner's rows
            first, and ownership masks in packed and token-choice order.
            True means the owner is responsible for that row.
        """
        lengths = sizes.sum(axis=1)
        ends = jnp.cumsum(lengths)
        starts = ends - lengths
        positions = jnp.arange(len(order))
        packed = (positions >= starts[:, None]) & (positions < ends[:, None])
        indexed = jnp.zeros_like(packed).at[:, order].set(packed, unique_indices=True)
        # Rotate the entire permutation so unused rows keep distinct destinations.
        rotations = (starts[:, None] + positions) % len(order)
        return starts, rotations, packed, indexed

    @staticmethod
    def project(
        kernel: PermuteProject | ProjectCombine,
        x: jax.Array,
        weights: jax.Array,
        counts: jax.Array,
        order: jax.Array,
    ) -> jax.Array:
        """Project each sender's rows with the local slice of the weights.

        Args:
            kernel: Read tokens by index or write projections by index.
            x: Input tokens or packed rows [senders, rows, inputs].
            weights: Group matrices [groups, inputs, outputs].
            counts: Group sizes [senders, groups].
            order: Permutation from packed rows to flattened token choices
                for each sender, including padding. A gather encodes a
                masked choice by inverting the bits of its position.

        Returns:
            Projected rows [senders, assignments, outputs] in packed order
            for a gather or token-choice order for a restore.
        """
        mesh = jax.sharding.get_abstract_mesh()
        owners = get_mesh_axes_for(Axes.N_EXPERT.value)
        parts = prod(mesh.shape[n] for n in owners)
        gather = isinstance(kernel, PermuteProject)
        choices = order.shape[1] // x.shape[1]
        tile = RaggedDot.tile_size()
        if tile is None:
            raise ValueError("The local projection requires a supported device")
        padding = -order.shape[1] % tile

        def local(
            x: jax.Array, w: jax.Array, sizes: jax.Array, indices: jax.Array
        ) -> jax.Array:
            rows, sizes, indices = x[0], sizes[0], indices[0]

            def project_sender(args: tuple[jax.Array, ...]) -> jax.Array:
                inputs, counts, start, order = args
                # Pad only the local matrix multiply. The counts exclude
                # these extra rows and the exchange never sends them.
                if gather:
                    # A masked choice reads the extra zero row, even if
                    # another expert needs the original token.
                    ids = jnp.where(order >= 0, order // choices, len(inputs))
                    ids = jnp.pad(ids, (0, padding), constant_values=len(inputs))
                    rows = jnp.pad(inputs, ((0, 1), (0, 0)))
                    y = kernel(rows, w, counts, ids)[: len(order)]
                    return jnp.roll(y, start, axis=0)
                # Give every padding row a unique destination past the
                # last real choice so it cannot overwrite a result.
                tail = jnp.arange(len(order), len(order) + padding, dtype=order.dtype)
                ids = jnp.concatenate((order, tail))
                aligned = jnp.pad(
                    jnp.roll(inputs, -start, axis=0), ((0, padding), (0, 0))
                )
                return kernel(aligned, w, counts, ids)[: len(order)]

            if parts == 1:
                return project_sender((rows, sizes, jnp.asarray(0), indices))[None]

            sizes = sizes.reshape(parts, -1)
            # Routing needs the original permutation, including masked choices.
            positions = (
                jnp.where(indices >= 0, indices, ~indices) if gather else indices
            )
            starts, rotations, packed, indexed = BatchedProjection.routes(
                sizes, positions
            )
            indexed = indexed.reshape(parts, len(rows), choices)
            rotated = indices[rotations]
            counts, offsets, orders, owned, selected = jax.lax.all_to_all(  # type: ignore[no-untyped-call]
                (sizes, starts, rotated, packed[..., None], indexed),
                owners,
                split_axis=0,
                concat_axis=0,
            )
            tokens = ExpertExchange(owners, indexed.any(axis=-1), selected)
            assignments = ExpertExchange(owners, packed, owned)
            source, destination = (
                (tokens, assignments) if gather else (assignments, tokens)
            )

            answers = jax.lax.map(
                project_sender, (source.dispatch(rows), counts, offsets, orders)
            )
            return destination.combine(answers)[None]

        # Split the features between the two projections. Routing sees
        # complete token embeddings even when the expert is narrower.
        features = get_mesh_axes_for(Axes.N_EMBD_FF.value)
        axes = (None, features) if gather else (features, None)
        return GroupedMatmul.project_with_axes(axes, local, x, weights, counts, order)
