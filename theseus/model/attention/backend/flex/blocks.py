"""Convert Flex visibility rules into FlashAttention's two lists per row.

A key tile can be empty, completely visible or partly visible. Padding
can move a tile from full to partial or remove it altogether. The same
classification works in reverse when a gradient kernel owns a key tile
and needs the queries that could read it.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from ...mask import Mask
from ..base import QueryHeads
from ..fa4.mask import BlockMask, MaskRule
from .padding import key_tile_counts, partition_tiles
from .tiles import TileList, pack_key_bits


#### public classes ####


@dataclass(frozen=True)
class TilePattern:
    """Describe which parts of each tile a structural mask leaves visible.

    The last two axes always index query tiles then key tiles. Windows
    share a single table across heads. A custom mask can give each head
    its own pattern, including a different set of partly visible tiles.

    Attributes:
        active: True if any pair in a tile is visible.
        full: True if every pair is visible.
        pages: Index of each tile's bit pattern. Page zero allows all
            pairs, including in a full tile made partial by padding.
        bits: One copy of each distinct pattern, packed along the key
            axis. Windows need neither pages nor bits.
    """

    active: np.ndarray[Any, Any]
    full: np.ndarray[Any, Any]
    pages: np.ndarray[Any, Any] | None = None
    bits: np.ndarray[Any, Any] | None = None

    #### public methods ####

    @staticmethod
    @lru_cache(maxsize=16)
    def new(
        mask: Mask, length: int, heads: int, queries: int, keys: int
    ) -> "TilePattern | None":
        """Locate visible tiles and record the exceptions inside partial tiles.

        For a window we can compare the smallest and largest key minus
        query in each rectangle with the window bounds. Other masks use
        the same counts as native Flex. Only partial tiles need bits.

        Args:
            mask: Structural visibility before batch padding.
            length: Tokens per sequence, divisible by both tile sizes.
            heads: Total query heads across devices.
            queries: Query tokens in each tile.
            keys: Key tokens in each tile, a multiple of 32.

        Returns:
            A cached pattern, or None when recording partial tiles would
            need more than eight tiles per query block on average or
            more than 16 MiB of bits. Native Flex can evaluate such masks
            directly as it reads the keys.
        """
        if type(mask).__call__ is Mask.__call__:
            first, last = mask.key_offsets
            delta = np.arange(0, length, keys) - np.arange(0, length, queries)[:, None]
            low, high = delta - queries + 1, delta + keys - 1
            lower = -length if first is None else first
            upper = length if last is None else last
            active = (high >= lower) & (low <= upper)
            full = (low >= lower) & (high <= upper)
            return TilePattern(active[None], full[None])

        counts = TileList.rectangle_counts(mask, length, heads, queries, keys, False)
        active, full = counts > 0, counts == queries * keys
        partial = active & ~full
        count = int(np.count_nonzero(partial))
        if not count:
            return TilePattern(active, full)
        tile_bytes = queries * keys // 8
        if (
            count > 8 * heads * (length // queries)
            or (count + 1) * tile_bytes > 16 << 20
        ):
            return None

        def pack_tile(position: jax.Array) -> jax.Array:
            """Pack the structural visibility of one partial tile in key order."""
            head, row, column = position
            i = row * queries + jnp.arange(queries)[:, None]
            j = column * keys + jnp.arange(keys)[None, :]
            flags = jnp.broadcast_to(mask(i, j, head=head), (queries, keys))
            return pack_key_bits(flags)

        with (
            jax.ensure_compile_time_eval(),
            jax.sharding.use_abstract_mesh(jax.sharding.AbstractMesh((), ())),
        ):
            positions = jnp.asarray(np.argwhere(partial), dtype=jnp.int32)
            # Keep up to 4 MiB of boolean flags in flight while tracing.
            batch = min(count, max(1, (4 << 20) // (queries * keys)))
            packed = np.asarray(lax.map(pack_tile, positions, batch_size=batch))

        # A diagonal or local band often repeats the same few patterns
        # across thousands of tiles. Compare each tile as one byte string.
        patterns = packed.reshape(count, -1).view(np.dtype((np.void, tile_bytes)))
        _, unique, ids = np.unique(
            patterns.ravel(), return_index=True, return_inverse=True
        )
        pages = np.zeros(counts.shape, dtype=np.int32)
        pages[partial] = ids + 1
        bits = np.empty((1 + len(unique), queries, keys // 32), np.int32)
        bits[0] = -1
        bits[1:] = packed[unique]
        return TilePattern(active, full, pages, bits)


#### public functions ####


def block_lists(
    mask: Mask,
    shape: tuple[int, ...],
    heads: QueryHeads,
    rows: int,
    columns: int,
    padding_mask: jax.Array | None = None,
    *,
    transpose: bool = False,
    min_tokens: int = 0,
) -> BlockMask | None:
    """List full and partial tiles for one FlashAttention pass.

    Suppose a query tile reads key tiles 0 and 3, and only key 7 in
    tile 0 is padding. Tile 3 goes in the full list and tile 0 in the
    partial list. If all keys in tile 0 are padding, it disappears from
    both lists. Each batch item gets its own lists at execution time.

    Args:
        mask: Rule for which keys each query can read, before padding.
        shape: Local query shape [batch, tokens, query heads, features].
        heads: Total query head count and the first head on this device.
        rows: Tokens held fixed, queries in forward and keys in backward.
        columns: Tokens fetched at a time along the other axis.
        padding_mask: Optional [batch, tokens] array. False hides a key.
        transpose: If True, list queries for each key tile.
        min_tokens: Require more than this many fetched tokens on average
            per row before padding. Short lists can favor native Flex.

    Returns:
        Full and partial tile lists and the visibility test for partial
        tiles. Returns None if the shape, mask or list lengths require
        a native kernel.
    """
    batch, length, local_heads, _ = shape
    queries, keys = (columns, rows) if transpose else (rows, columns)
    if length % rows or length % columns or keys % 32:
        return None
    shared = type(mask).__call__ is Mask.__call__
    offsets = mask.key_offsets if shared else (None, None)
    query_step = None
    if transpose and shared and padding_mask is not None and keys % queries == 0:
        # A whole key tile fits into an integer number of query tiles.
        # Padding can change how many queries need checking, but cannot
        # introduce a gap between the queries that read this key tile.
        if offsets == (None, None):
            query_step = 0
        elif offsets[1] == 0:
            query_step = keys // queries
    if padding_mask is not None and query_step is not None and offsets[0] is None:
        # Full and causal rows have at most one boundary. The diagonal
        # comes first, followed by the remaining queries in order.
        first_query = jnp.arange(length // keys, dtype=jnp.int32) * query_step
        total = length // queries - first_query
        average = length - query_step * queries * (length // keys - 1) // 2
        if average <= min_tokens:
            return None
        valid = key_tile_counts(padding_mask, keys)[:, None]
        complete = jnp.where(valid == keys, total - query_step, 0)
        checked = jnp.where(valid > 0, total - complete, 0)
        rule = MaskRule(
            offsets=offsets, padded=True, shared_heads=True, query_step=query_step
        )
        return BlockMask(
            complete, None, checked, None, rule, (pack_key_bits(padding_mask),)
        )
    pattern = TilePattern.new(mask, length, heads.count, queries, keys)
    if pattern is None:
        return None
    active, full = pattern.active, pattern.full
    if transpose:
        active, full = active.swapaxes(1, 2), full.swapaxes(1, 2)
    if active.sum() * columns <= active.shape[0] * active.shape[1] * min_tokens:
        return None
    share_lists = shared and (
        padding_mask is not None or not np.array_equal(active, full)
    )
    first = 0 if heads.first is None else heads.first

    def local(array: Any) -> jax.Array:
        """Select this device's heads and share the result across the batch."""
        if shared:
            nheads = 1 if share_lists else local_heads
            return jnp.broadcast_to(
                jnp.asarray(array), (batch, nheads, *array.shape[1:])
            )
        shard = lax.dynamic_slice_in_dim(jnp.asarray(array), first, local_heads)
        return jnp.broadcast_to(shard, (batch, *shard.shape))

    tensors: tuple[jax.Array, ...] = ()
    if pattern.pages is not None:
        pages = lax.dynamic_slice_in_dim(jnp.asarray(pattern.pages), first, local_heads)
        tensors = (pages, jnp.asarray(pattern.bits))
    rule = MaskRule(
        offsets=offsets,
        packed_tile=(queries, keys) if pattern.pages is not None else None,
        padded=padding_mask is not None,
        shared_heads=shared,
        query_step=query_step,
    )
    if padding_mask is None:
        counts, indices = compact_tiles(full)
        full_lists = local(counts), local(indices)
        if np.array_equal(active, full):
            return BlockMask(*full_lists)
        counts, indices = compact_tiles(active & ~full)
        return BlockMask(
            *full_lists, local(counts), local(indices), rule, tensors or None
        )

    valid = key_tile_counts(padding_mask, keys)
    tensors = (*tensors, pack_key_bits(padding_mask))
    if transpose:
        # Every query in a list reads the same key tile. If the key tile
        # contains padding, extend the partial list to include all full
        # tiles. The indices stay constant across batches.
        if query_step is None:
            full_counts, indices = compact_tiles(full)
            full_indices = local(indices)
        else:
            # A sliding window has another partial boundary at its far
            # end. Only the full tiles form a single consecutive run.
            full_counts = full.sum(-1, dtype=np.int32)
            full_indices = None
        totals, partial_indices = compact_tiles(active & ~full, extra=full)
        complete = jnp.where(valid[:, None] == keys, local(full_counts), 0)
        checked = jnp.where(valid[:, None] > 0, local(totals) - complete, 0)
        return BlockMask(
            complete, full_indices, checked, local(partial_indices), rule, tensors
        )

    # Prepare only the columns the structural mask allows. Sign marks
    # partial tiles and zero fills unused slots, as in partition_tiles().
    counts = active.sum(-1)
    capacity = int(counts.max())
    candidates = np.zeros((*counts.shape, capacity), np.int32)
    slots = np.arange(capacity) < counts[..., None]
    numbers = np.nonzero(active)[-1].astype(np.int32) + 1
    candidates[slots] = np.where(full[active], numbers, -numbers)
    source = jnp.asarray(candidates)
    if not shared:
        source = lax.dynamic_slice_in_dim(source, first, local_heads)
    full_count, full_idx, partial_count, partial_idx = partition_tiles(
        source, valid, keys
    )
    return BlockMask(full_count, full_idx, partial_count, partial_idx, rule, tensors)


def compact_tiles(
    active: np.ndarray[Any, Any], *, extra: np.ndarray[Any, Any] | None = None
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Move selected tile numbers to the start of each row in sequence order.

    Args:
        active: Boolean array whose last axis selects column tiles.
        extra: Optional static tiles to append to each list. Backward
            can then select either the prefix or the entire list by count.

    Returns:
        Integer counts and column indices. For example, a row containing
        [True, False, True] has count 2 and starts with [0, 2].
    """
    counts = active.sum(-1, dtype=np.int32)
    totals = counts if extra is None else counts + extra.sum(-1, dtype=np.int32)
    slots = np.arange(max(1, totals.max()), dtype=np.int32)
    columns = np.nonzero(active)[-1]
    indices = np.full(
        (*counts.shape, slots.size), columns[0] if columns.size else 0, np.int32
    )
    indices[slots < counts[..., None]] = columns
    if extra is not None:
        tail = (slots >= counts[..., None]) & (slots < totals[..., None])
        indices[tail] = np.nonzero(extra)[-1]
    return totals, indices
