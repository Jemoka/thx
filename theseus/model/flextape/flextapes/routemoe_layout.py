"""Route tokens through expert buffers with a fixed number of rows.

Each row in an expert's buffer is a slot. The first token below asks
for experts 0 and 1. The second asks for expert 1 twice, but that expert
has just one slot left. Only the first of those two requests gets a slot.

    import jax.numpy as jnp
    from theseus.model.flextape.flextapes.routemoe_layout import Layout

    tokens = jnp.array([[4.0], [8.0]])
    ids = jnp.array([[0, 1], [1, 1]])
    buffer = jnp.zeros((2, 2, 1))  # Two experts, two slots each, one feature.
    packed, source, layout = Layout.pack(tokens, ids, buffer)
    packed.tolist()  # [[[4.0], [0.0]], [[4.0], [8.0]]]

Suppose the experts return their inputs unchanged. The second token
gets only a quarter of its value back. Its other weight went to the
request that did not fit.

    weights = jnp.array([[0.5, 0.5], [0.25, 0.75]])
    layout.combine(packed, weights, source).tolist()  # [[4.0], [2.0]]

Dropless routing keeps one row per choice and has no fixed slots.
"""

from __future__ import annotations
from typing import NamedTuple
import jax
from jax import Array
import jax.numpy as jnp


class Layout(NamedTuple):
    """Record which token choices filled which expert slots.

    Number the choices from zero, reading each token's choices from left
    to right before moving to the next token. An expert accepts choices
    in that order until it runs out of slots. Repeated choices count
    separately, even when they come from the same token.

    Attributes:
        order: Choice numbers grouped by expert, including overflow.
        expert: Expert number for each choice in that order.
        slot: Slot number in that order. Overflow points to the last slot.
        keep: True for each choice in that order that got a slot.
        valid: Boolean array [experts, capacity]. True marks a filled slot.
        by_slot: Original choice number for each filled slot.
        by_token: Flat buffer row for each original [token, choice] pair.
            Each rejected choice has its own out-of-bounds row.
        sorted_position: Index in ``order`` for each filled slot.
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
    def from_choices(
        cls, ids: Array, experts: int, capacity: int, kind: str = "stable"
    ) -> Layout:
        """Assign slots in token order and record both directions of the lookup.

        Args:
            ids: Expert numbers in [tokens, choices] order. Each number
                must be between zero and ``experts - 1``, inclusive.
            experts: Number of experts.
            capacity: Number of slots available to each expert.
            kind: How to group choices. ``"stable"`` counts after sorting.
                ``"parallel"`` counts the original choices independently.
                ``"word"`` sorts each expert and choice number together
                when the pair fits in a signed 32-bit integer.

        Returns:
            A layout that relates the original choices to the filled slots.
        """
        size = ids.size
        i = jnp.arange(size, dtype=jnp.int32)
        flat = ids.ravel().astype(jnp.int32)
        shift = (size - 1).bit_length()
        if kind == "word" and experts << shift <= 2**31:
            key = jnp.sort((flat << shift) | i, stable=False)
            expert, order = key >> shift, key & ((1 << shift) - 1)
        else:
            # Match the graph's stable sort and separate lookup of the expert IDs.
            order = jnp.argsort(flat, stable=True)
            expert = flat[order]
        counts = jnp.bincount(expert if kind == "stable" else flat, length=experts)
        starts = jnp.cumsum(counts) - counts
        rank = i - starts[expert]
        keep = rank < capacity
        slot = jnp.minimum(rank, capacity - 1)
        row = jnp.arange(capacity, dtype=jnp.int32)
        valid = row[None, :] < jnp.minimum(counts, capacity)[:, None]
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

    @classmethod
    def pack(cls, x: Array, ids: Array, buffer: Array) -> tuple[Array, Array, Layout]:
        """Add each accepted token row to its slot in an expert's buffer.

        Args:
            x: Token features shaped [tokens, features].
            ids: Expert numbers shaped [tokens, choices].
            buffer: Initial values shaped [experts, capacity, features].
                Use zeros to start with empty slots.

        Returns:
            The updated buffer, the source token numbers in expert order
            and the layout. Pass the source numbers to ``layout.combine``
            so both operations share the same sort and token lookup.
        """
        layout = cls.from_choices(ids, buffer.shape[0], buffer.shape[1])
        tokens = jnp.broadcast_to(
            jnp.arange(len(x), dtype=jnp.int32)[:, None], ids.shape
        )
        source = tokens.ravel()[layout.order]
        rows = jnp.where(layout.keep[:, None], x[source], 0)
        packed = buffer.at[layout.expert, layout.slot].add(rows)
        return packed, source, layout

    def combine(self, out: Array, weights: Array, source: Array) -> Array:
        """Sum the weighted expert answers for each token.

        Args:
            out: Expert answers shaped [experts, capacity, features].
            weights: Router weights in the original [tokens, choices] order.
            source: Token number for each choice in expert order, as
                returned by ``Layout.pack``. Include rejected choices.

        Returns:
            One row per token, shaped [tokens, features]. Rejected choices
            contribute zero and the remaining weights stay unchanged.
        """
        values = jnp.where(self.valid[..., None], out, 0)[self.expert, self.slot]
        rates = weights.ravel()[self.order]
        weighted = values * rates[:, None].astype(out.dtype)
        updates = jnp.where(self.keep[:, None], weighted, 0)
        return (
            jnp.zeros((len(weights), out.shape[-1]), out.dtype).at[source].add(updates)
        )

    def read_outputs(self, out: Array) -> Array:
        """Look up the answer for each choice before applying router weights.

        Args:
            out: Expert answers shaped [experts, capacity, features].

        Returns:
            Answers in [tokens, choices, features] order, with a zero row
            for every choice that did not get a slot.
        """
        return (
            out.reshape(-1, out.shape[-1])
            .at[self.by_token]
            .get(mode="fill", fill_value=0, unique_indices=True)
        )

    @staticmethod
    def assigned_rows(ids: Array, experts: int, capacity: int, kind: str) -> Array:
        """Find the flat buffer row for each choice without packing the tokens.

        Args:
            ids: Expert numbers shaped [tokens, choices].
            experts: Number of experts.
            capacity: Number of slots available to each expert.
            kind: Use ``"scan"`` to count earlier requests for each expert
                or ``"tile"`` to count them in blocks. The sorting methods
                in ``Layout.from_choices`` give the same slot assignments.

        Returns:
            Row numbers shaped like ``ids``. Row ``expert * capacity + slot``
            belongs to that expert. Each rejected choice gets a distinct
            out-of-bounds row so a masked lookup can return zero.
        """
        flat = ids.ravel()
        i = jnp.arange(ids.size)
        if kind == "scan":
            counts = jnp.cumsum(jax.nn.one_hot(flat, experts, dtype=jnp.int32), axis=0)
            rank = counts[i, flat] - 1
        elif kind == "tile":
            block = 32
            groups = jnp.pad(
                flat, (0, -ids.size % block), constant_values=experts
            ).reshape(-1, block)
            counts = jax.nn.one_hot(groups, experts, dtype=jnp.int32).sum(1)
            before = jnp.cumsum(counts, 0) - counts
            same = groups[:, :, None] == groups[:, None, :]
            local = jnp.tril(same, k=-1).sum(-1).ravel()
            rank = before[i // block, flat] + local[: ids.size]
        else:
            return Layout.from_choices(ids, experts, capacity, kind).by_token
        return jnp.where(
            rank < capacity, flat * capacity + rank, experts * capacity + i
        ).reshape(ids.shape)

    @staticmethod
    def slot_order(
        ids: Array, experts: int, capacity: int, kind: str
    ) -> tuple[Array, Array]:
        """Find the original choice that filled each expert slot.

        Args:
            ids: Expert numbers shaped [tokens, choices].
            experts: Number of experts.
            capacity: Number of slots available to each expert.
            kind: Use ``"top"`` to select the first arrivals directly when
                there are at least as many choices as slots per expert.
                ``"tile"`` inverts the block counts from ``assigned_rows``.
                Otherwise use the ordering from ``Layout.from_choices``.

        Returns:
            Choice numbers and a mask, both shaped [experts, capacity].
            Where the mask is True, the number indexes ``ids.ravel()``.
            Ignore the number for an empty slot.
        """
        if kind == "top" and capacity <= ids.size:
            matches = ids.ravel()[None, :] == jnp.arange(experts)[:, None]
            # Among matching assignments, the first arrival wins in stable top-k.
            values, order = jax.lax.top_k(matches.astype(jnp.int32), capacity)
            return order, values > 0
        if kind == "tile":
            row = Layout.assigned_rows(ids, experts, capacity, kind).ravel()
            mapped = (
                jnp.full((experts * capacity,), ids.size)
                .at[row]
                .set(jnp.arange(ids.size), mode="drop", unique_indices=True)
            )
            return mapped.reshape(experts, capacity), (mapped < ids.size).reshape(
                experts, capacity
            )
        layout = Layout.from_choices(ids, experts, capacity, kind)
        return layout.by_slot, layout.valid
