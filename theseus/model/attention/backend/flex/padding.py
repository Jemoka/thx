"""Skip wholly padded key tiles and identify the tiles that need a mask.

The structural mask gives each row a short list of candidate keys.
Padding can remove some of those keys on every call. One Triton program
per row compacts the candidates in parallel. Heads that share a window
need only one copy of the list per example.
"""

from typing import Any, cast

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton


#### public functions ####


def key_tile_counts(padding_mask: jax.Array, keys: int) -> jax.Array:
    """Count real keys in each tile, including tiles with holes.

    Args:
        padding_mask: Boolean array shaped [batch, tokens]. True marks
            a key that a query may read if the structural mask allows it.
        keys: Tokens in a key tile. Must divide the sequence length.

    Returns:
        Int32 counts shaped [batch, key tiles]. A zero count lets every
        query skip that tile. A count of keys means there is no padding
        in the tile.
    """
    flags = padding_mask.reshape(padding_mask.shape[0], -1, keys)
    return flags.sum(-1, dtype=jnp.int32)


def partition_tiles(
    candidates: jax.Array, valid: jax.Array, keys: int | None = None
) -> tuple[jax.Array, ...]:
    """Keep the key tiles that contain real tokens for each batch item.

    Candidate numbers start at one so that zero can fill unused slots.
    A negative number means some pairs in the tile are hidden by the
    structural mask. For example, [1, -3, 0] describes a full tile at
    index 0 and a partial tile at index 2.

    Native Flex checks individual pairs in every visited tile. Give
    FlashAttention the key tile width as well so it can skip that check
    in tiles that are both structurally full and free of padding.

    Args:
        candidates: Signed tile numbers shaped [heads, rows, slots].
            A single head can supply the lists for the entire model.
        valid: Counts from key_tile_counts(), one row per batch item.
        keys: Number of keys per tile, or None to keep a single list.

    Returns:
        Counts shaped [batch, heads, rows] and zero-based tile indices
        with an extra slots axis. Only the first count indices are used.
        When keys is given, the first two arrays describe full tiles and
        two more describe partial tiles.
    """
    heads, rows, capacity = candidates.shape
    batch = valid.shape[0]
    # Pad to a full Triton vector. Every lane writes its own slot,
    # including the ones past the last candidate.
    width = 1 << (capacity - 1).bit_length()
    if width != capacity:
        candidates = jnp.pad(candidates, ((0, 0), (0, 0), (0, width - capacity)))

    def split(
        source: Any,
        sizes: Any,
        counts: Any,
        indices: Any,
        partial_counts: Any = None,
        partial_indices: Any = None,
    ) -> None:
        """Assign each candidate a slot in its destination list."""
        row, head, example = pl.program_id(0), pl.program_id(1), pl.program_id(2)
        slots = jnp.arange(width, dtype=jnp.int32)
        value = source[head, row, slots]
        column = jnp.maximum(jnp.abs(value) - 1, 0)
        real = sizes[example, column]
        active = (value != 0) & (real > 0)

        def compact(keep: jax.Array, totals: Any, output: Any) -> None:
            """Write retained columns in order and fill unused slots from the end."""
            flags = keep.astype(jnp.int32)
            rank = lax.cumsum(flags, 0)
            totals[example, head, row] = jnp.sum(flags)
            position = jnp.where(keep, rank - 1, width - 1 - slots + rank)
            output[example, head, row, position] = column

        if keys is None:
            compact(active, counts, indices)
        else:
            full = (value > 0) & (real == keys)
            compact(full, counts, indices)
            compact(active & ~full, partial_counts, partial_indices)

    count = jax.ShapeDtypeStruct((batch, heads, rows), jnp.int32)  # type: ignore[no-untyped-call]
    indices = jax.ShapeDtypeStruct((*count.shape, width), jnp.int32)  # type: ignore[no-untyped-call]
    outputs = (count, indices) if keys is None else (count, indices, count, indices)
    kernel = pl.pallas_call(
        split,
        name="partition_tiles",
        grid=(rows, heads, batch),
        out_shape=outputs,
        compiler_params=triton.CompilerParams(num_warps=1 if width <= 128 else 4),
        interpret=jax.default_backend() == "cpu",
    )
    return cast(tuple[jax.Array, ...], kernel(candidates, valid))
