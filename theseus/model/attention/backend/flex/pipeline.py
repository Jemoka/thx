"""Double-buffered attention with one query tile per thread block.

Hopper reads each score tile as soon as it computes it. Blackwell starts
the next Q @ K.T while normalizing the current scores. Each key buffer
can be reused after scoring. Each value buffer must wait for weights @ V.
"""

from functools import partial
from typing import Any, cast

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as gpu

from theseus.model.utils import softmax
from ...mask import Mask
from ...modifier import FetchWith
from ..base import ModifierInputs, QueryHeads
from .base import FlexAttention
from .mma import MMA
from .modification import ModifierTile
from .tiles import TileList, pack_key_bits


#### private functions ####


def _attention_kernel(
    q: Any,
    k: Any,
    v: Any,
    key_bits: Any,
    tiles: TileList,
    modifier: ModifierTile | None,
    out: Any,
    log_normalizer: Any,
    query: Any,
    keys: Any,
    values: Any,
    row_logsum: Any,
    query_ready: Any,
    key_ready: Any,
    value_ready: Any,
    mma_scratch: tuple[Any, ...],
    buffers: Any,
    *,
    mask: Mask,
    mma: type[MMA],
    grid_names: tuple[str, str, str],
) -> None:
    """Compute one tile of attended queries using Mosaic's shared-memory buffers."""
    batch_axis, head_axis, tile_axis = grid_names
    batch = lax.axis_index(batch_axis)
    head = lax.axis_index(head_axis)
    group = lax.div(head, jnp.int32(q.shape[2] // k.shape[2]))
    tile = tiles.query_tile(lax.axis_index(tile_axis))
    row = tile * mma.ROWS
    width = q.shape[-1]
    query_slice = (batch, pl.ds(row, mma.ROWS), head)
    gpu.copy_gmem_to_smem(q.at[query_slice], query, query_ready)

    if modifier is not None and modifier.fetch_with is FetchWith.QUERY:
        modifier.fetch(buffers, batch, row, 0, query_ready)

    def fetch(index: jax.Array, slot: Any, *, load_keys: bool) -> None:
        """Start copying a key or value tile into the requested buffer."""
        source, buffer, ready = (
            (k, keys, key_ready) if load_keys else (v, values, value_ready)
        )
        start = tiles.tile_number(index) * tiles.columns
        src = (batch, pl.ds(start, tiles.columns), group)
        gpu.copy_gmem_to_smem(source.at[src], buffer.at[slot], ready.at[slot])

        if (
            modifier is not None
            and load_keys
            and modifier.fetch_with is FetchWith.KEYVALUE
        ):
            modifier.fetch(buffers, batch, start, slot, ready.at[slot])

    first_tile, end_tile = (
        tiles.batch_bounds(batch, head, tile)
        if tiles.rows == tiles.columns
        else tiles.batch_bounds(batch, head, tile, row)
    )

    @pl.when(first_tile < end_tile)
    def fetch_first() -> None:
        """Load the first visible keys and values into the first buffer."""
        fetch(first_tile, 0, load_keys=True)
        fetch(first_tile, 0, load_keys=False)

    def score(slot: Any) -> jax.Array | None:
        """Start the query-key product for a buffered key tile."""
        return mma.scores(query, gpu.transpose_ref(keys.at[slot], (1, 0)), mma_scratch)

    if mma.wait_scores is not None:

        @pl.when(first_tile + 1 < end_tile)
        def fetch_second_key() -> None:
            """Preload the second key tile while the first one is being scored."""
            fetch(first_tile + 1, 1, load_keys=True)

    shape = (mma.ROWS, tiles.columns)
    i = gpu.broadcasted_iota(jnp.int32, shape, 0, layout=mma.LAYOUT) + row
    j = gpu.broadcasted_iota(jnp.int32, shape, 1, layout=mma.LAYOUT)

    def attend_to_tile(
        position: jax.Array,
        state: tuple[jax.Array, jax.Array, jax.Array | None],
        *,
        masked: bool = True,
        prefetch: bool | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array | None]:
        """Update the running softmax and weighted values for one key tile."""
        maximum, total, numerator = state
        index = tiles.tile_number(position)
        slot = (position - first_tile) & 1

        fetch_next = position + 1 < end_tile if prefetch is None else prefetch

        if mma.wait_scores is None:

            @pl.when(fetch_next)
            def prefetch_keys() -> None:
                """Load the next keys into the other buffer."""
                fetch(position + 1, 1 - slot, load_keys=True)

            gpu.barrier_wait(key_ready.at[slot])
            pending = position > first_tile
            scores = score(slot)
            assert scores is not None
        else:
            pending = position > first_tile
            scores = mma.wait_scores(pending, mma_scratch)

            @pl.when(fetch_next)
            def score_next() -> None:
                """Start scoring the next keys before normalizing this tile."""
                gpu.barrier_wait(key_ready.at[1 - slot])
                score(1 - slot)

        # The previous V product has finished reading the slot we now refill.
        @pl.when(fetch_next)
        def prefetch_values() -> None:
            """Load the next values once their buffer is free."""
            fetch(position + 1, 1 - slot, load_keys=False)

        columns = j + index * tiles.columns
        valid = jnp.asarray(True)
        if key_bits is not None:
            # Each scalar load supplies 32 key flags to the entire warpgroup.
            words = tiles.columns // 32
            word = key_bits[batch, index * words]
            for part in range(1, words):
                next_word = key_bits[batch, index * words + part]
                word = jnp.where(j >= 32 * part, next_word, word)
            valid = ((word >> (j & 31)) & 1) != 0
        keep = tiles.visibility(mask, i, columns, head, valid) if masked else None
        # A modifier sees natural logits. The online softmax then only
        # needs to convert to base two, so its remaining scale is one.
        if modifier is not None:
            scores = modifier.apply(
                buffers, slot, scores * (width**-0.5), i, columns, head, mma.LAYOUT
            )
        if mma.wait_scores is not None:
            # K[n] is free. Finish reading its token data before the
            # next transfer overwrites that same shared-memory slot.
            if modifier is not None and modifier.fetch_with is FetchWith.KEYVALUE:
                gpu.commit_smem()  # type: ignore[no-untyped-call]

            @pl.when(position + 2 < end_tile)
            def prefetch_later_key() -> None:
                """Reuse the current buffer for the keys two visits ahead."""
                fetch(position + 2, slot, load_keys=True)

        maximum, total, scale, weights = softmax.update(
            scores,
            keep,
            maximum,
            total,
            width if modifier is None else 1,
            max_log2_weight=mma.MAX_LOG2_WEIGHT if q.dtype == jnp.bfloat16 else 0.0,
        )
        return (
            maximum,
            total,
            mma.accumulate(
                numerator,
                pending,
                scale,
                weights,
                values.at[slot],
                value_ready.at[slot],
                mma_scratch,
            ),
        )

    maximum = gpu.layout_cast(
        jnp.full((mma.ROWS,), -jnp.inf, jnp.float32), mma.LAYOUT.reduce(1)
    )
    total = gpu.layout_cast(jnp.zeros((mma.ROWS,), jnp.float32), mma.LAYOUT.reduce(1))
    numerator = mma.zero(width)
    gpu.barrier_wait(query_ready)
    if mma.wait_scores is not None:

        @pl.when(first_tile < end_tile)
        def score_first() -> None:
            """Start the first query-key product before entering the loop."""
            gpu.barrier_wait(key_ready.at[0])
            score(0)

    maximum, total, numerator = tiles.reduce_tiles(
        key_bits,
        first_tile,
        end_tile,
        attend_to_tile,
        (maximum, total, numerator),
    )
    numerator = mma.finish(numerator, first_tile < end_tile, mma_scratch)
    inverse = lax.broadcast_in_dim(
        lax.reciprocal(jnp.maximum(total, 1.0)), numerator.shape, (0,)
    )
    query[...] = (numerator * inverse).astype(q.dtype)
    if row_logsum is not None:
        # Backward uses exp2. Empty rows have no visible scores to reconstruct.
        row_logsum[...] = jnp.where(
            total > 0, maximum + jnp.log2(jnp.maximum(total, 1.0)), 0.0
        )
    gpu.commit_smem()  # type: ignore[no-untyped-call]
    gpu.copy_smem_to_gmem(query, out.at[query_slice])
    if row_logsum is not None:
        gpu.copy_smem_to_gmem(
            row_logsum, log_normalizer.at[batch, head, pl.ds(row, mma.ROWS)]
        )
    gpu.wait_smem_to_gmem(0)


#### public functions ####


def tiled_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    padding_mask: jax.Array | None,
    mask: Mask,
    mma: type[MMA],
    *,
    query_heads: QueryHeads | None = None,
    save_normalizer: bool = False,
    modification: ModifierInputs | None = None,
) -> tuple[jax.Array, jax.Array | None]:
    """Compute attention with a Mosaic kernel that keeps one query tile in memory.

    Each GPU thread block reads only the key and value tiles needed by
    its queries. It updates the weighted sum as each tile arrives, so the
    full attention matrix never needs to be stored.

    Args:
        q: Query heads shaped [batch, tokens, query heads, features].
        k: Keys shaped [batch, tokens, key heads, features].
        v: Values with the same shape as k.
        padding_mask: [batch, tokens] flags. True marks real keys.
        mask: Chooses which keys each query can read.
        mma: Forward matrix operations for this chip.
        query_heads: Global head count and the first local query head.
        save_normalizer: Keep row totals for the backward pass.
        modification: Optional score modifier, weights and token data.

    Returns:
        Values with the shape of q, plus the FP32 base-two log sum
        of exponentials per query when requested. Otherwise None.
    """
    batch, length, heads, width = q.shape
    transforms = (gpu.TilingTransform((8, 64)), gpu.SwizzleTransform(128))
    query = gpu.SMEM((mma.ROWS, width), q.dtype, transforms=transforms)
    # Bound the shared memory occupied by the two pairs of KV buffers.
    # At 64 keys per tile, two thread blocks fit even for 128-wide heads.
    columns = mma.COLUMNS
    kv = gpu.SMEM((2, columns, width), q.dtype, transforms=transforms)
    modifier = None
    if modification is not None:
        modifier = ModifierTile(
            modification, query_heads.first if query_heads else None
        )
    grid_names = FlexAttention.mosaic_grid_names()
    kernel = gpu.kernel(
        partial(_attention_kernel, mask=mask, mma=mma, grid_names=grid_names),
        # Mosaic maps the last axis to CUDA x. Neighboring blocks for
        # one head reuse the same streamed tiles from L2.
        grid=(batch, heads, length // mma.ROWS),
        grid_names=grid_names,
        out_type=(
            q,
            jax.ShapeDtypeStruct((batch, heads, length), jnp.float32)  # type: ignore[no-untyped-call]
            if save_normalizer
            else None,
        ),
        scratch_types=(
            query,
            kv,
            kv,
            gpu.SMEM((mma.ROWS,), jnp.float32) if save_normalizer else None,
            gpu.Barrier(
                num_arrivals=modifier.arrivals(FetchWith.QUERY) if modifier else 1
            ),
            gpu.Barrier(
                num_barriers=2,
                num_arrivals=modifier.arrivals(FetchWith.KEYVALUE) if modifier else 1,
            ),
            gpu.Barrier(num_barriers=2),
            mma.scratch(width, q.dtype),
            modifier.buffers(mma.ROWS, columns) if modifier else None,
        ),
        compiler_params=gpu.CompilerParams(approx_math=True),
    )
    key_bits = None if padding_mask is None else pack_key_bits(padding_mask)
    tiles = TileList.new(
        mask, length, query_heads or heads, mma.ROWS, columns, pair_columns=True
    )
    if padding_mask is not None and modifier is None:
        tiles = tiles.padded(padding_mask, heads)
    return cast(
        tuple[jax.Array, jax.Array | None], kernel(q, k, v, key_bits, tiles, modifier)
    )
