"""Replace the local projection after tokens have been sorted by expert."""

import os
from collections.abc import Callable, Iterable, Mapping
from math import prod
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax.extend import core
from jax.sharding import PartitionSpec as P

from theseus.model.axes import Axes, get_mesh_axes_for
from theseus.model.flextape import FlexTape
from theseus.model.moe.kernels import RaggedDot
from theseus.registry import flextape


@flextape("grouped_matmul")
class GroupedMatmul(FlexTape):
    """Multiply each group of consecutive rows by its own weight matrix.

    For counts [2, 0, 1], the first two rows use matrix 0, the next
    row uses matrix 2 and any remaining rows are padding. No expert
    needs to multiply another expert's rows.

    A sender that owns every expert can project its own rows even if
    the token function normalizes them before the first dot or adds
    a residual after the last. The weights are shared across senders.

    Match only the ordinary BF16 ragged dot. Routing and communication
    stay outside the kernel. The GPU and TPU kernels support reverse-mode
    differentiation. Use ``hole`` around the dot for forward mode.
    """

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Find projections with whole row tiles on the current device.

        Args:
            producers: Operations indexed by their output variables.

        Yields:
            The packed rows, group weights and counts to try with ``match``.
        """
        for _, dot, senders, owners in cls.projections_for_axes(
            producers, Axes.N_EXPERT.value, Axes.BATCH.value
        ):
            # Without an exchange each sender needs all of its experts.
            if owners > 1:
                return
            if cls.supports(dot):
                rows, weights, sizes = (
                    cast(jax.core.ShapedArray, v.aval) for v in dot.invars
                )
                prefix = (senders,) if senders > 1 else ()
                yield (
                    rows.update(shape=(*prefix, *rows.shape)),  # type: ignore[no-untyped-call]
                    weights,
                    sizes.update(shape=(*prefix, *sizes.shape)),  # type: ignore[no-untyped-call]
                )

    @staticmethod
    def projections_for_axes(
        producers: Mapping[core.Var, core.JaxprEqn],
        group_axis: str | None,
        batch_axis: str | None,
    ) -> Iterable[tuple[core.JaxprEqn, core.JaxprEqn, int, int]]:
        """Find ragged dots that fit the map's logical axes.

        Args:
            producers: Operations indexed by their output variables.
            group_axis: Logical axis that distributes experts across devices,
                or None when each device has all the experts.
            batch_axis: Logical axis that splits tokens among senders,
                or None for a single sender.

        Yields:
            The enclosing operation, the ragged dot for one sender, the
            number of senders and the number of expert owners. For one
            sender the enclosing operation is the dot itself.
        """
        mesh = jax.sharding.get_abstract_mesh()
        batch = get_mesh_axes_for(batch_axis)
        owners = get_mesh_axes_for(group_axis)
        features = get_mesh_axes_for(Axes.N_EMBD_FF.value)
        remaining = set(mesh.axis_names) - set(mesh.manual_axes)
        if (
            not set(owners).issubset(batch)
            or not remaining.issuperset((*batch, *features))
            or set(batch).intersection(features)
            or any(mesh.shape[n] > 1 for n in remaining.difference(batch, features))
        ):
            return
        senders = prod(mesh.shape[n] for n in batch)
        parts = prod(mesh.shape[n] for n in owners)
        # The packed interpreter maps a single dot over senders. It leaves
        # a lone dot in place when there is no sender loop.
        for eq in producers.values():
            if senders > 1 and eq.primitive.name == "scan":
                body = eq.params["jaxpr"].eqns
                if (
                    len(body) != 1
                    or len(eq.invars) != 3
                    or eq.params["length"] != senders
                ):
                    continue
                dot = body[0]
            elif senders == 1:
                dot = eq
            else:
                continue
            if dot.primitive.name == "ragged_dot_general":
                yield eq, dot, senders, parts

    @staticmethod
    def supports(eq: core.JaxprEqn) -> bool:
        """Check whether the device can project one sender's rows.

        Args:
            eq: An unbatched ragged dot, possibly inside a loop.

        Returns:
            True for BF16 projections with whole row tiles. A tensor rank
            can pad the last feature tile after it receives its weights.
        """
        tile = RaggedDot.tile_size()
        return (
            tile is not None
            and GroupedMatmul.supports_features(eq)
            and cast(jax.core.ShapedArray, eq.invars[0].aval).shape[0] % tile == 0
        )

    @staticmethod
    def supports_features(eq: core.JaxprEqn) -> bool:
        """Check that the kernel can multiply one sender's feature matrices.

        Args:
            eq: A ragged dot with rows, expert matrices and group counts.

        Returns:
            True when kernels are enabled, the BF16 matrices and int32 counts
            have compatible shapes, and at least one feature dimension splits
            evenly across the tensor-parallel devices. The caller checks row
            alignment because an exchange may pad the rows before projection.
        """
        if os.environ.get("THESEUS_PURE_JAX") == "1" or len(eq.invars) != 3:
            return False
        mesh = jax.sharding.get_abstract_mesh()
        features = get_mesh_axes_for(Axes.N_EMBD_FF.value)
        parts = prod(mesh.shape[name] for name in features)
        x, weights, counts = (v.aval for v in eq.invars)
        return (
            isinstance(x, jax.core.ShapedArray)
            and isinstance(weights, jax.core.ShapedArray)
            and isinstance(counts, jax.core.ShapedArray)
            and x.ndim == 2
            and weights.ndim == 3
            and counts.ndim == 1
            and x.dtype == weights.dtype == jnp.bfloat16
            and counts.dtype == jnp.int32
            and weights.shape[:2] == (counts.shape[0], x.shape[1])
            and counts.shape[0] > 0
            and x.shape[0] > 0
            and all(d > 0 for d in weights.shape[1:])
            and any(d % parts == 0 for d in weights.shape[1:])
        )

    @staticmethod
    def match(x: jax.Array, weights: jax.Array, counts: jax.Array) -> jax.Array:
        """Project consecutive groups of rows.

        Args:
            x: Packed rows [rows, inputs] or [senders, rows, inputs].
            weights: Matrices shaped [groups, inputs, outputs].
            counts: Number of rows per group, one vector per sender.

        Returns:
            Projected rows with the same leading dimensions as x.
            Rows past the last group are zero.
        """
        if x.ndim == 2:
            return jax.lax.ragged_dot(x, weights, counts)
        return cast(
            jax.Array,
            jax.lax.map(
                lambda pair: jax.lax.ragged_dot(pair[0], weights, pair[1]),
                (x, counts),
            ),
        )

    @staticmethod
    def run(x: jax.Array, weights: jax.Array, counts: jax.Array) -> jax.Array:
        """Run the grouped projection on GPU or TPU.

        Args:
            x: Packed rows [rows, inputs] or [senders, rows, inputs].
            weights: Matrices shaped [groups, inputs, outputs].
            counts: Number of rows per group, one vector per sender.

        Returns:
            Projected rows with the same leading dimensions as x.
            Each sender keeps its zero padding.
        """

        # Each device sees one sender and the weights shared across senders.
        # Strip the optional singleton dimension for the local kernel.
        def project_sender(
            rows: jax.Array, matrices: jax.Array, sizes: jax.Array
        ) -> jax.Array:
            local = RaggedDot()(
                rows.reshape(rows.shape[-2:]), matrices, sizes.reshape(-1)
            )
            return local.reshape(*rows.shape[:-1], matrices.shape[-1])

        return GroupedMatmul.project(project_sender, x, weights, counts)

    @staticmethod
    def project(
        kernel: Callable[..., jax.Array],
        x: jax.Array,
        weights: jax.Array,
        counts: jax.Array,
        *routing: jax.Array,
    ) -> jax.Array:
        """Split the wider feature axis across tensor-parallel devices.

        Args:
            kernel: Local projection, including any exchange between owners.
            x: Input rows shaped [rows, inputs] or [senders, rows, inputs].
            weights: Matrices shaped [groups, inputs, outputs].
            counts: Group sizes, one vector per sender for batched inputs.
            *routing: Indices or scores with the same sender axes as x.

        Returns:
            The projection with partial sums combined across input shards.
        """
        features = get_mesh_axes_for(Axes.N_EMBD_FF.value)
        axes = (
            (features, None)
            if weights.shape[1] > weights.shape[2]
            else (None, features)
        )
        return GroupedMatmul.project_with_axes(
            axes, kernel, x, weights, counts, *routing
        )

    @staticmethod
    def project_with_axes(
        axes: tuple[tuple[str, ...] | None, tuple[str, ...] | None],
        kernel: Callable[..., jax.Array],
        x: jax.Array,
        weights: jax.Array,
        counts: jax.Array,
        *routing: jax.Array,
    ) -> jax.Array:
        """Keep a feature dimension sharded while exchanging and projecting rows.

        Args:
            axes: Preferred mesh axes for input and output features, in that
                order. Use None for the replicated dimension. If the chosen
                dimension cannot split evenly, the other one takes the split.
            kernel: Local projection that takes rows, weights, counts and any
                routing arrays. It may exchange rows with other expert owners.
            x: Input rows shaped [rows, inputs] or [senders, rows, inputs].
            weights: Expert matrices shaped [groups, inputs, outputs].
            counts: Group sizes shaped [groups] or [senders, groups].
            *routing: Additional indices or scores passed to the kernel,
                split across senders in the same way as x.

        Returns:
            Projected rows with the same sender axes as x. When devices split
            input features, they sum their partial answers before returning.
        """
        mesh = jax.sharding.get_abstract_mesh()
        remaining = set(mesh.axis_names) - set(mesh.manual_axes)
        if not remaining:
            return kernel(x, weights, counts, *routing)

        # Keep the feature split throughout the exchange. If only the
        # kernel is sharded, XLA gathers the full hidden width to send it.
        batched = x.ndim == 3
        batch = get_mesh_axes_for(Axes.BATCH.value) if batched else ()
        owners = get_mesh_axes_for(Axes.N_EXPERT.value) if batched else ()
        prefix = (batch or None,) if batched else ()
        inputs, outputs = axes
        parts = prod(mesh.shape[name] for name in (inputs or outputs or ()))
        if parts == 1:
            inputs = outputs = None
        elif (weights.shape[1] if inputs else weights.shape[2]) % parts:
            # The matcher checks that at least one feature dimension
            # divides evenly. Use the other one if the first cannot split.
            inputs, outputs = outputs, inputs

        shared = P(*prefix)  # type: ignore[no-untyped-call]
        rows = P(*prefix, None, inputs)  # type: ignore[no-untyped-call]
        matrices = P(owners or None, inputs, outputs)  # type: ignore[no-untyped-call]

        @jax.shard_map(
            mesh=mesh,
            axis_names=remaining,
            check_vma=False,
            in_specs=(rows, matrices, shared, *(shared for _ in routing)),
            out_specs=P(*prefix, None, outputs),  # type: ignore[no-untyped-call]
        )
        def local(
            rows: jax.Array,
            weight: jax.Array,
            *routing: jax.Array,
        ) -> jax.Array:
            result = kernel(rows, weight, *routing)
            if inputs is not None:
                return cast(jax.Array, jax.lax.psum(result, inputs))  # type: ignore[no-untyped-call]
            return result

        return local(x, weights, counts, *routing)
