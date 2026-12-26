"""Run independent groups of interleaved tokens as ordinary attention.

For a checkerboard, query i of head h reads keys with j % 2 == (i+h) % 2.
Pair adjacent tokens and treat their positions in the pair as extra heads.
The keys and values are already ordered this way in memory. Swap the two
queries for odd heads, apply ordinary attention, then undo the swap.

Each head can pair the groups differently. Before padding, every row
must read its entire key group and nothing else. When padding is present,
each group needs its own key flags, so it becomes a separate batch item.
"""

from functools import lru_cache
from math import gcd
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ...mask import Mask
from ..base import QueryHeads
from .tiles import TileList


#### public functions ####


@lru_cache(maxsize=16)
def key_groups(mask: Mask, length: int, heads: int) -> np.ndarray[Any, Any] | None:
    """Find which group of keys each group of queries can read.

    Assign each token to its position modulo the group count. For
    example, a checkerboard has two groups, even and odd.
    If even queries read odd keys and odd queries read even keys, the
    result for that head is [1, 0].

    Flex can treat each group as a separate attention head only when
    every query reads all the keys in one group and each group is used
    once. The check covers every query and key, even at the end of the
    sequence. Flex runs it while JAX traces the call and caches the result.

    Args:
        mask: Rule for deciding which keys a query can read on each head.
        length: Tokens in one sequence, shared by queries and keys.
        heads: Total query heads across all devices.

    Returns:
        An integer array shaped [heads, groups]. Entry [h, g] gives the
        key group read by query group g on head h. Returns None if the
        mask or sequence length cannot use this layout.
    """
    if length < 256 or length % 256 or type(mask).__call__ is Mask.__call__:
        return None
    counts = TileList.tile_counts(mask, length, heads, 64)
    count = int(counts[0, 0, 0])
    if count == 0 or 4096 % count or not (counts == count).all():
        return None
    groups = 4096 // count
    if groups == 1 or 64 % groups or length % (groups * 128):
        return None

    with (
        jax.ensure_compile_time_eval(),
        jax.sharding.use_abstract_mesh(jax.sharding.AbstractMesh((), ())),
    ):
        ids = jnp.arange(groups)
        template = jax.lax.map(
            lambda h: jnp.broadcast_to(
                mask(ids[:, None], ids[None, :], head=h), (groups, groups)
            ).astype(jnp.bool_),
            jnp.arange(heads),
        )
        pattern = np.asarray(template)
        if not (pattern.sum(1) == 1).all() or not (pattern.sum(2) == 1).all():
            return None

        # Equal tile counts alone cannot establish equivalence. Check every
        # pair, including distant exceptions, in at most 4 MiB of flags.
        rows = 64 * gcd(length // 64, max(1, (4 << 20) // (64 * length)))
        chunks = length // rows
        keys = jnp.arange(length)[None, :]

        def matches(index: jax.Array) -> jax.Array:
            """Check one chunk of query rows against the proposed group assignment."""
            head = index // chunks
            queries = (index % chunks) * rows + jnp.arange(rows)[:, None]
            expected = template[head, queries % groups, keys % groups]
            return jnp.all(mask(queries, keys, head=head) == expected)

        if not np.asarray(jax.lax.map(matches, jnp.arange(heads * chunks))).all():
            return None
    return np.asarray(pattern.argmax(axis=2), dtype=np.int32)


def permute_queries(
    x: jax.Array, order: np.ndarray[Any, Any], heads: QueryHeads
) -> jax.Array:
    """Rearrange nearby tokens to line up queries with their key groups.

    Each head has its own order. For example, [1, 0] exchanges tokens
    0 and 1, 2 and 3, and so on. A device uses only the rows of the
    order table for its own heads.

    Args:
        x: Queries or attention outputs shaped [batch, tokens, local
            query heads, features]. Tokens must divide evenly into groups.
        order: Integer array shaped [global query heads, groups]. Each row
            is a permutation giving the input group for each output group.
            Use the inverse of key_groups() to pack queries and the original
            order to put the attended values back in sequence order.
        heads: Total query head count and the first head on this device.

    Returns:
        An array with the same shape and dtype as x, in the requested order.
    """
    batch, length, local, width = x.shape
    groups = order.shape[1]
    if (order == np.arange(groups)).all():
        return x
    first = 0 if heads.first is None else heads.first
    indices = jax.lax.dynamic_slice_in_dim(jnp.asarray(order), first, local)
    pairs = x.reshape(batch, length // groups, groups, local, width)
    if groups == 2:
        odd = indices[:, 0, None] == 1
        return jnp.where(odd, pairs[:, :, ::-1], pairs).reshape(x.shape)
    # Group and local head together identify a unique packed head.
    ids = (indices.T * local + jnp.arange(local)).reshape(-1)
    return unsafe_permute_heads(fold_heads(x, groups), ids).reshape(x.shape)


@jax.custom_vjp
def unsafe_permute_heads(x: jax.Array, ids: jax.Array) -> jax.Array:
    """Reorder attention heads without checking that the indices are a permutation.

    For example, [2, 0, 1] puts head 2 first. The backward pass applies
    the inverse order [1, 2, 0] to the incoming gradients. Each input head
    must appear exactly once. Repeated, missing or out-of-range indices
    can silently produce incorrect gradients.

    Args:
        x: Attention data shaped [batch, tokens, heads, features].
        ids: One-dimensional integer array containing each head index
            from zero through the number of heads minus one exactly once.

    Returns:
        An array with the shape and dtype of x. Output head i contains
        the values from input head ids[i].
    """
    return jnp.take(x, ids, axis=2, mode="clip", unique_indices=True)


unsafe_permute_heads.defvjp(
    lambda x, ids: (unsafe_permute_heads(x, ids), jnp.argsort(ids)),
    lambda inverse, dy: (unsafe_permute_heads(dy, inverse), None),
)


def fold_heads(x: jax.Array, groups: int) -> jax.Array:
    """Treat interleaved token groups as separate attention heads.

    With two groups and one head, tokens [a, b, c, d] become two heads
    with sequences [a, c] and [b, d]. A reshape preserves the order of
    the underlying values.

    Args:
        x: Queries, keys or values shaped [batch, tokens, heads, features].
        groups: Number of interleaved groups. Must divide the token count.

    Returns:
        An array shaped [batch, tokens / groups, groups * heads, features].
    """
    batch, length, local, width = x.shape
    return x.reshape(batch, length // groups, groups * local, width)


def fold_batch(x: jax.Array, groups: int) -> jax.Array:
    """Give each interleaved group its own sequence and padding flags.

    For example, split [a, b, c, d] into two batch items [a, c] and
    [b, d]. Applying the same split to queries, keys, values and padding
    keeps each key together with the flag that controls its visibility.

    Args:
        x: Attention data or padding flags with batch and tokens first.
        groups: Number of groups per example. Must divide the token count.

    Returns:
        An array with the batch size multiplied by groups and the token
        count divided by groups. Any remaining axes stay in place.
    """
    batch, length, *rest = x.shape
    tokens = length // groups
    grouped = x.reshape(batch, tokens, groups, *rest).swapaxes(1, 2)
    return grouped.reshape(batch * groups, tokens, *rest)
