"""Tell FlashAttention which tiles to read and which pairs to check inside them.

The kernel visits two lists per row. It uses every score in a full tile.
For a partial tile it calls a small CuTe function on each query-key pair.
Both passes use the same function, even though the backward pass holds
keys fixed and visits queries.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp


#### public classes ####


@dataclass(frozen=True)
class MaskRule:
    """Describe the test FlashAttention applies inside a partial tile.

    Only the geometry and the kind of test go into the compiled kernel.
    The caller supplies the actual mask bits and padding as array inputs.
    Changing which keys are padding therefore reuses the same kernel.

    Attributes:
        offsets: Inclusive lower and upper bounds on key minus query.
            None at either end leaves that side open.
        packed_tile: Query and key dimensions of a tile whose visibility
            is stored as bits. None means the offsets describe the mask.
        padded: Whether to check the batch's padding bits as well.
        shared_heads: Whether all heads use the same lists of tiles.
        query_step: Number of query tiles by which the first visit
            advances for each successive key tile in backward. None
            means that the caller supplies explicit indices.
    """

    offsets: tuple[int | None, int | None] = (None, None)
    packed_tile: tuple[int, int] | None = None
    padded: bool = False
    shared_heads: bool = False
    query_step: int | None = None

    #### public methods ####

    def predicate(self) -> Any:
        """Create the CuTe function that decides whether to keep a score.

        Returns:
            A FlashAttention mask_mod callback. Its first two auxiliary
            arrays, when present, map each tile to a row of packed mask
            bits and store those bits. Padding occupies the last array.
        """
        import cutlass
        from cutlass import cute
        from .vendor.utils import scalar_to_ssa

        first, last = self.offsets
        packed = self.packed_tile is not None
        rows, columns = self.packed_tile or (1, 1)
        padded = self.padded

        @cute.jit  # type: ignore[misc]
        def visible(
            batch: Any, head: Any, query: Any, key: Any, seqlen: Any, aux: Any
        ) -> Any:
            """Return one visibility bit at the absolute query and key indices."""
            i, j = query[0], key[0]
            keep = cutlass.Boolean(True)
            if cutlass.const_expr(first is not None):
                keep = keep & (j >= i + first)
            if cutlass.const_expr(last is not None):
                keep = keep & (j <= i + last)
            if cutlass.const_expr(packed):
                page = aux[0][head[0], i // rows, j // columns]
                word = aux[1][page, i % rows, (j % columns) // 32]
                keep = keep & (((word >> (j % 32)) & 1) != 0)
            if cutlass.const_expr(padded):
                word = aux[-1][batch[0], j // 32]
                keep = keep & (((word >> (j % 32)) & 1) != 0)
            return scalar_to_ssa(keep, cutlass.Boolean)

        return visible


@dataclass(frozen=True)
class BlockMask:
    """List the tiles to visit in each row of a FlashAttention call.

    Each count has shape [batch, heads, rows]. Each index array adds a
    final axis with room for the longest list. Only the first count
    entries of a list are read. A singleton head axis can serve every
    head when the mask is the same for all heads.

    Attributes:
        counts: Number of fully visible tiles per row.
        indices: Column numbers of those full tiles. None for a run
            whose start and length determine all the column numbers.
        partial_counts: Number of tiles that need a per-pair check.
        partial_indices: Column numbers of those partial tiles. None
            for an implicit run or when there are no partial tiles.
        rule: Test for a pair in a partial tile, or None for full tiles only.
        tensors: Runtime arrays read by the test. See MaskRule.predicate().
    """

    counts: jax.Array
    indices: jax.Array | None
    partial_counts: jax.Array | None = None
    partial_indices: jax.Array | None = None
    rule: MaskRule | None = None
    tensors: tuple[jax.Array, ...] | None = None

    #### public methods ####

    def operands(self) -> tuple[Any, jax.Array, jax.Array | None]:
        """Give the JAX buffers to pass to the CuTe launcher.

        Returns:
            The partial list, full counts and full indices. A partial
            list groups its counts, indices and visibility data together.
            If there are no partial tiles, only zero counts are needed.
        """
        if self.partial_counts is None:
            return jnp.zeros_like(self.counts), self.counts, self.indices
        partial = self.partial_counts, self.partial_indices, self.tensors
        return partial, self.counts, self.indices


#### public types ####


BlockLists = Callable[[int, int, jax.Array | None], BlockMask | None]
"""Build lists given the fixed and fetched tile sizes and optional key padding.

Forward holds queries fixed. Backward holds keys fixed. A result of None
tells Flex to use its native kernel for this pass.
"""


#### public functions ####


def schedule_causal_tiles(
    kernel: Any, rule: MaskRule | None, *, backward: bool
) -> None:
    """Start the longest rows of causal attention first.

    The last query can read every key. In reverse, the first key can
    contribute to every query. Schedule all heads of those tiles first
    so that the last few blocks on the GPU have less work left to do.
    Padding still controls the tile lists and the order within each row.

    Args:
        kernel: A fixed-length, single-split SM80, SM90 or SM120 kernel.
            Its tile scheduler is set before CuTe compiles the launch.
        rule: Visibility rule for partial tiles. Without padding, the
            forward pass keeps Dao's own causal scheduler.
        backward: Whether each block owns a key tile instead of a query tile.
    """
    padded_causal = rule is not None and rule.shared_heads and rule.offsets == (None, 0)
    if not padded_causal and not (backward and kernel.is_causal):
        return

    from cutlass import cute
    from .vendor.tile_scheduler import SingleTileScheduler

    class CausalRows(SingleTileScheduler):  # type: ignore[misc]
        """Assign adjacent thread blocks to the heads of the same tile."""

        #### public methods ####

        @staticmethod
        def get_grid_shape(params: Any) -> tuple[Any, Any, Any]:
            """Launch one block per head, tile and batch item.

            Args:
                params: Dao's fixed-length, single-split launch parameters.

            Returns:
                CUDA grid dimensions with the head varying fastest.
            """
            return params.num_head, params.num_block, params.num_batch

        @staticmethod
        def create(params: Any) -> Any:
            """Map one CUDA block to its original attention coordinates.

            Args:
                params: The same parameters used to size the grid.

            Returns:
                A scheduler counting query tiles down in forward or key
                tiles up in backward.
            """
            head, row, batch = cute.arch.block_idx()
            tile = row if backward else params.num_block - 1 - row
            return SingleTileScheduler(params, (tile, head, batch))

    kernel.tile_scheduler = CausalRows


def sparse_tensors(
    partial: Any, counts: Any, indices: Any, rule: MaskRule | None
) -> tuple[Any, Any]:
    """Expose one set of tile lists to the FlashAttention kernel.

    Args:
        partial: Partial list from BlockMask.operands(), or zero counts.
        counts: Number of full tiles, or None for ordinary dense attention.
        indices: Full tile indices, or None for a consecutive run.
        rule: How to interpret the lists and check partial tiles.
            None means every listed tile is fully visible.

    Returns:
        Block-sparse tensor views and the auxiliary data for the mask.
        The views are None for ordinary dense attention.
    """
    from cutlass import Int32, cute
    from .vendor.block_sparsity import BlockSparseTensors
    from .vendor.utils import AuxData

    if counts is None:
        return None, AuxData()
    if isinstance(partial, tuple):
        partial_counts, partial_indices, tensors = partial
    else:
        partial_counts, partial_indices, tensors = partial, indices, None

    def share(tensor: Any) -> Any:
        """Use the same per-example array for each query head."""
        if tensor is None:
            return None
        stride = (tensor.stride[0], 0, *tensor.stride[2:])
        return cute.make_tensor(
            tensor.iterator, cute.make_layout(tensor.shape, stride=stride)
        )

    if rule is not None and rule.shared_heads:
        partial_counts, counts = share(partial_counts), share(counts)
        partial_indices, indices = share(partial_indices), share(indices)

    if rule is not None and rule.query_step is not None:
        # A CuTe counting tensor returns base + row * step + position.
        # The diagonal starts at row * step and full tiles follow it.
        step = rule.query_step
        shape = (*counts.shape, counts.shape[2] * max(1, step))
        layout = cute.make_layout(shape, stride=(0, 0, step, 1))
        indices = cute.make_tensor(Int32(step), layout)
        if partial_indices is None:
            partial_indices = cute.make_tensor(Int32(0), layout)
    blocks = BlockSparseTensors(partial_counts, partial_indices, counts, indices)
    return blocks, AuxData(tensors)
