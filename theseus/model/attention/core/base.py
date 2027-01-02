"""A core returns (attended heads, payload) to its layer.

Dot-product attention returns (y, None). GatedDeltaCore returns the new
recurrent matrix alongside y. Only the layer writes the cache.

For dot-product attention, keep Core.__call__ and override the step you need.

    preprocess_qkv(heads)        ForkingCore weights values before attention.
    attend(inputs, backend)      Each device calls dwim on its own heads.
    postprocess_attn(y, heads)   GatedCore scales each output feature.

The layer supplies cached keys and values. The projector merges the results.
The first and last steps pass their inputs through by default, so a subclass
can replace either without calling super(). Both see the projected heads.

A logical axis describes the data, such as the batch or query heads. Its
mesh axes identify the devices dividing that work. For 16 query heads,
two key/value heads and four devices, each pair shares one key/value head.

    device            0       1       2       3
    query heads      0-3     4-7    8-11   12-15
    key/value head    0       0       1       1

An outer shard_map can already own some of the mesh axes. Core splits only
the remaining axes and gives each mask the original query head numbers.
"""

from math import prod
from typing import Any

import jax
from flax.linen import nowrap
from flax.linen.spmd import logical_to_mesh_axes
from jax.sharding import AbstractMesh, PartitionSpec as P

from theseus.model.axes import Axes
from theseus.model.module import Module
from theseus.model.parameterization import ActivationGroup, scale_activation
from ..backend import (
    BaseAttentionBackend,
    Builtin,
    FA4,
    FlexAttention,
    JaxHopper,
    JaxTPU,
    Tlex,
)
from ..backend.base import Inputs, ModifierInputs, QueryHeads
from ..dwim import dwim
from ..mask import Mask
from ..modifier import Modifier
from ..projector.base import Projections


MeshAxes = str | tuple[str, ...] | None


#### public classes ####


class Core(Module):
    """Run attention on projected heads, dividing examples and heads across devices.

    Each device sees complete token sequences. Subclasses can transform
    the projected heads before attention or change the attended values
    before the layer combines the heads.
    """

    #### public methods ####

    @classmethod
    def components(cls) -> list[type[Any]]:
        """Collect settings for all backends, including explicitly named kernels.

        Returns:
            The reference backend, the built-in backend and accelerator backends.
        """
        return [
            BaseAttentionBackend,
            Builtin,
            JaxTPU,
            JaxHopper,
            FA4,
            FlexAttention,
            Tlex,
        ]

    def __call__(
        self,
        heads: Projections,
        *,
        backend: str | BaseAttentionBackend,
        mask: Mask | jax.Array | None,
        padding_mask: jax.Array | None,
        offset: jax.Array | None,
        modifier: Modifier | None = None,
        modifications: Any = None,
        payload: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[jax.Array, dict[str, Any] | None]:
        """Run dot-product attention on projected heads.

        Args:
            heads: Queries, keys, values and any extra projections.
            backend: Implementation name or instance. Use "auto" to select one.
            mask: Mask or boolean [batch, heads, queries, keys] table.
                True permits a pair. None permits every pair.
            padding_mask: [batch, keys] flags. False excludes a key.
            offset: First query's zero-based slot, including left padding.
                None starts at zero.
            modifier: Optional function applied to scores before softmax.
            modifications: Arrays supplying one value per query or key.
            payload: Previous state for recurrent cores. Unused here.
            **kwargs: Inputs for preprocess_qkv, such as cumulative_scores.

        Returns:
            The attended heads and None. Recurrent cores return their
            next state in place of None.
        """
        heads = self.preprocess_qkv(heads, **kwargs)
        inputs = Inputs.new(
            scale_activation(heads.q, ActivationGroup.QUERY),
            heads.k,
            heads.v,
            mask=mask,
            padding_mask=padding_mask,
            offset=offset,
            modifier=modifier,
            modifications=modifications,
        )
        y = self.attend(inputs, backend)
        return self.postprocess_attn(y, heads), None

    @nowrap
    def preprocess_qkv(self, heads: Projections, **kwargs: Any) -> Projections:
        """Change projections before attention.

        Args:
            heads: Projected queries, keys and values.
            **kwargs: Extra layer inputs such as fork scores.

        Returns:
            The projections to attend with. Defaults to the original heads.
        """
        return heads

    @nowrap
    def postprocess_attn(self, y: jax.Array, heads: Projections) -> jax.Array:
        """Change the result before the output projection.

        Args:
            y: Attended values shaped [batch, queries, heads, features].
            heads: Original projections, including any learned gate.

        Returns:
            The updated values. Defaults to y.
        """
        return y

    @nowrap
    def attend(
        self, inputs: Inputs, backend: str | BaseAttentionBackend = "auto"
    ) -> jax.Array:
        """Divide examples and heads across devices before calling dwim.

        Each device reads complete sequences. A key head can serve
        multiple devices. An outer shard_map may already split heads
        across hosts. Core can divide the remaining heads among devices
        on each host. Two hosts with four devices each can split the
        head dimension eight ways.

        Args:
            inputs: Projected arrays and masks built by Inputs.new.
            backend: Implementation name or instance for each device.

        Returns:
            Values shaped [batch, queries, query heads, value width].
        """
        mesh = jax.sharding.get_abstract_mesh()
        if mesh.empty or mesh.size == 1:
            return dwim(inputs, backend)

        q, k, v, offset = inputs.q, inputs.k, inputs.v, inputs.offset
        axes = logical_to_mesh_axes((Axes.BATCH.value, Axes.N_ATTN.value))
        assert axes is not None
        _, batch_axes = self._already_mapped_and_remaining_mesh_axes(axes[0], mesh)
        outer_head_axes, head_axes = self._already_mapped_and_remaining_mesh_axes(
            axes[1], mesh
        )

        batch_size, _, query_heads, _ = q.shape
        kv_heads = k.shape[2]
        batch_devices = self._device_count_sharing_one_logical_axis(batch_axes, mesh)
        if batch_size % batch_devices:
            batch_axes = None

        # Four devices can split 16 query heads into groups of four.
        # With two KV heads, each pair of devices reads the same KV head.
        head_devices = self._device_count_sharing_one_logical_axis(head_axes, mesh)
        if query_heads % head_devices or (
            kv_heads % head_devices and head_devices % kv_heads
        ):
            head_axes, head_devices = None, 1

        outer_devices = self._device_count_sharing_one_logical_axis(
            outer_head_axes, mesh
        )
        total_query_heads = query_heads * outer_devices

        def query_head_range(first: jax.Array | None = None) -> QueryHeads:
            """Include head offsets from any enclosing device map."""
            # axis_index flattens a tuple in PartitionSpec order. An outer
            # map has already given us a contiguous range of query heads.
            if outer_head_axes is not None:
                start = jax.lax.axis_index(outer_head_axes) * query_heads
                first = start if first is None else start + first
            return QueryHeads(total_query_heads, first)

        if batch_axes is None and head_axes is None:
            return dwim(inputs._replace(query_heads=query_head_range()), backend)

        # Each device receives whole sequences. A shared head or mask
        # dimension stays replicated across its readers.
        query_spec = P(batch_axes, None, head_axes, None)  # type: ignore[no-untyped-call]
        kv_axes = None if kv_heads < head_devices else head_axes
        kv_spec = P(batch_axes, None, kv_axes, None)  # type: ignore[no-untyped-call]
        pad_spec = P(batch_axes, None) if inputs.padding_mask is not None else None  # type: ignore[no-untyped-call]
        table = None if isinstance(inputs.mask, Mask) else inputs.mask
        table_spec = None
        if table is not None:
            # A size-one dimension broadcasts across all examples or heads.
            table_spec = P(  # type: ignore[no-untyped-call]
                batch_axes if table.shape[0] > 1 else None,
                head_axes if table.shape[1] > 1 else None,
                None,
                None,
            )

        # Pass the cache position explicitly so it belongs to this map's mesh.
        offset_spec = P() if offset is not None else None  # type: ignore[no-untyped-call]

        # Learned weights are shared. Each example carries its own token data.
        modification = inputs.modification
        modification_spec = None
        if modification is not None:
            modification_spec = ModifierInputs(
                modification.module,
                jax.tree.map(lambda _: P(), modification.variables),  # type: ignore[no-untyped-call]
                jax.tree.map(lambda _: P(batch_axes, None), modification.data),  # type: ignore[no-untyped-call]
            )

        @jax.shard_map(
            mesh=mesh,
            in_specs=(
                offset_spec,
                query_spec,
                kv_spec,
                kv_spec,
                pad_spec,
                table_spec,
                modification_spec,
            ),
            out_specs=query_spec,
            check_vma=False,
        )
        def attend_on_device(
            offset: jax.Array | None,
            q: jax.Array,
            k: jax.Array,
            v: jax.Array,
            padding: jax.Array | None,
            table: jax.Array | None,
            modification: ModifierInputs | None,
        ) -> jax.Array:
            """Run the selected kernel on the examples and heads this device owns."""
            first = None
            if head_devices > 1:
                first = jax.lax.axis_index(head_axes) * q.shape[2]
                if 1 < kv_heads < head_devices:
                    kv_head = first // (query_heads // kv_heads)
                    k = jax.lax.dynamic_slice_in_dim(k, kv_head, 1, axis=2)
                    v = jax.lax.dynamic_slice_in_dim(v, kv_head, 1, axis=2)
            local = Inputs(
                q,
                k,
                v,
                inputs.mask if table is None else table,
                padding,
                offset,
                query_head_range(first),
                modification,
            )
            return dwim(local, backend)

        return attend_on_device(
            offset, q, k, v, inputs.padding_mask, table, modification
        )

    #### private methods ####

    @staticmethod
    def _already_mapped_and_remaining_mesh_axes(
        axes: MeshAxes, mesh: AbstractMesh
    ) -> tuple[MeshAxes, MeshAxes]:
        """Separate the axes already split by an outer map from those Core can split."""
        if axes is None or not mesh.manual_axes:
            return None, axes
        if isinstance(axes, str):
            return (axes, None) if axes in mesh.manual_axes else (None, axes)
        mapped = tuple(name for name in axes if name in mesh.manual_axes)
        remaining = tuple(name for name in axes if name not in mesh.manual_axes)
        return mapped or None, remaining or None

    @staticmethod
    def _device_count_sharing_one_logical_axis(
        axes: MeshAxes, mesh: AbstractMesh
    ) -> int:
        """Count the devices sharing a dimension across all its assigned mesh axes."""
        if axes is None:
            return 1
        names = (axes,) if isinstance(axes, str) else axes
        return prod(mesh.shape[name] for name in names)
