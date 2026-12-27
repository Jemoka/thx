"""Stable inverse routing maps and reverse-mode rules for MoE dispatch."""

from __future__ import annotations
from typing import NamedTuple
import jax
from jax import Array
import jax.numpy as jnp


class Layout(NamedTuple):
    """Map assignment numbers (token times k plus rank) to expert slots and back.

    Each token picks k experts. Number its choices in order as i = token * k +
    choice. For each expert, sort i from earliest to latest and keep only the
    first capacity choices.

    by_slot maps an occupied expert slot to i.
    by_token performs the inverse lookup and gives each dropped choice a
    distinct out-of-range index. These maps let both passes read rows without
    competing writes.
    """

    expert: Array
    slot: Array
    order: Array
    keep: Array
    valid: Array
    by_slot: Array
    by_token: Array
    sorted_position: Array

    @classmethod
    def _build(
        cls, ids: Array, experts: int, capacity: int, kind: str = "stable"
    ) -> Layout:
        """Keep each expert's earliest arrivals and preserve order within ties."""
        size = ids.size
        i = jnp.arange(size, dtype=jnp.int32)
        flat = ids.ravel().astype(jnp.int32)
        shift = (size - 1).bit_length()
        if kind == "word" and experts << shift <= 2**31:
            key = jnp.sort((flat << shift) | i, stable=False)
            expert, order = key >> shift, key & ((1 << shift) - 1)
        else:
            expert, order = jax.lax.sort_key_val(flat, i, is_stable=True)
        counts = jnp.bincount(expert if kind == "stable" else flat, length=experts)
        starts = jnp.cumsum(counts) - counts
        rank = i - starts[expert]
        keep = rank < capacity
        slot = jnp.minimum(rank, capacity - 1)
        row = jnp.arange(capacity)
        valid = row < counts[:, None]
        pos = jnp.minimum(starts[:, None] + row, size - 1)
        # Give each overflow entry its own out-of-bounds index for the masked gather.
        destination = jnp.where(
            keep, expert * capacity + rank, experts * capacity + jnp.arange(size)
        )
        inverse = jnp.zeros_like(order).at[order].set(destination, unique_indices=True)
        return cls(
            expert,
            slot,
            order,
            keep,
            valid,
            order[pos],
            inverse.reshape(ids.shape),
            pos,
        )

    def _read_outputs(self, out: Array) -> Array:
        """Read each retained output once, filling dropped assignments with zeros."""
        return (
            out.reshape(-1, out.shape[-1])
            .at[self.by_token]
            .get(mode="fill", fill_value=0, unique_indices=True)
        )

    @staticmethod
    def _assigned_rows(e: int, c: int, kind: str, ids: Array) -> Array:
        """Rank assignments in original order without sorting token rows."""
        flat = ids.ravel()
        i = jnp.arange(ids.size)
        if kind == "scan":
            counts = jnp.cumsum(jax.nn.one_hot(flat, e, dtype=jnp.int32), axis=0)
            rank = counts[i, flat] - 1
        elif kind == "tile":
            block = 32
            groups = jnp.pad(flat, (0, -ids.size % block), constant_values=e).reshape(
                -1, block
            )
            counts = jax.nn.one_hot(groups, e, dtype=jnp.int32).sum(1)
            before = jnp.cumsum(counts, 0) - counts
            same = groups[:, :, None] == groups[:, None, :]
            local = jnp.tril(same, k=-1).sum(-1).ravel()
            rank = before[i // block, flat] + local[: ids.size]
        else:
            return Layout._build(ids, e, c, kind).by_token
        return jnp.where(rank < c, flat * c + rank, e * c + i).reshape(ids.shape)

    @staticmethod
    def _slot_order(e: int, c: int, kind: str, ids: Array) -> tuple[Array, Array]:
        """Return the original assignment and validity of each padded expert slot."""
        if kind == "top" and c <= ids.size:
            matches = ids.ravel()[None, :] == jnp.arange(e)[:, None]
            # Among matching assignments, the first arrival wins in stable top-k.
            values, order = jax.lax.top_k(matches.astype(jnp.int32), c)
            return order, values > 0
        if kind == "tile":
            row = Layout._assigned_rows(e, c, kind, ids).ravel()
            mapped = (
                jnp.full((e * c,), ids.size)
                .at[row]
                .set(jnp.arange(ids.size), mode="drop", unique_indices=True)
            )
            return mapped.reshape(e, c), (mapped < ids.size).reshape(e, c)
        layout = Layout._build(ids, e, c, kind)
        return layout.by_slot, layout.valid
