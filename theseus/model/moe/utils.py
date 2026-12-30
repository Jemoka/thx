"""Exchange token embeddings among the ranks owning their selected experts."""

from dataclasses import dataclass
from math import gcd
from typing import cast

import jax
import jax.numpy as jnp


# A GPU copy program works on one slice of a peer's message. Keep each
# slice large enough to amortize its offsets and limit the table per peer.
_VALUES_PER_SLICE = 16_384
_MAX_SLICES_PER_PEER = 32

# A native TPU tile has eight rows of 128 values.
_TPU_TILE_ROWS = 8
_TPU_TILE_COLUMNS = 128


# Each scatter can allocate an FP32 copy of its updates. Aim for at
# least 128 MiB per scatter to avoid extra launches on smaller inputs.
# Cap the number of scatters so a popular token cannot blow up the graph.
VALUES_PER_SCATTER = 32 * 1024**2
_MAX_SCATTERS = 8


def tile_rows(rows: jax.Array) -> jax.Array:
    """Split each token into lines that a TPU can gather and send together.

    Args:
        rows: A matrix shaped [tokens, features].

    Returns:
        The same values shaped [tokens, lines, features per line], without
        padding. For example, `tile_rows(x)` turns [3, 2048] into [3, 8, 256].
        An offset of two still selects the third token.
    """
    width = rows.shape[-1]
    tile = _TPU_TILE_ROWS * _TPU_TILE_COLUMNS
    lines = max(1, gcd(width, tile) // _TPU_TILE_COLUMNS)
    return rows.reshape(len(rows), lines, width // lines)


def sum_rows(base: jax.Array, destinations: jax.Array, rows: jax.Array) -> jax.Array:
    """Add each incoming row to its destination, summing repeated destinations.

    Two experts can answer the same token. With three incoming answers
    and two tokens, the first and last answers here both go to token 0.

        answers = jnp.array([[1., 2.], [3., 4.], [5., 6.]])
        tokens = jnp.array([0, 1, 0])
        sum_rows(jnp.zeros((2, 2)), tokens, answers)
        # [[6., 8.], [3., 4.]]

    Args:
        base: Initial sums shaped [destinations, features].
        destinations: One zero-based index per incoming row. Use
            `len(base)` for padding. Negative indices count from the end.
        rows: Values to add, shaped [incoming rows, features].

    Returns:
        Updated sums with the shape and dtype of `base`. Accumulation uses
        at least FP32. Rows outside the destination buffer contribute
        nothing and receive zero gradient.
    """
    dtype = jnp.promote_types(base.dtype, jnp.float32)
    columns = _TPU_TILE_COLUMNS
    width = rows.shape[-1]
    device = jax.sharding.get_abstract_mesh().abstract_device
    if device is not None and device.platform == "tpu" and width > columns:

        def sum_columns(index: jax.Array, result: jax.Array) -> jax.Array:
            # A partial last tile overlaps the previous one. Start from
            # the original buffer so overlapping columns get the same sum.
            offset = jnp.minimum(index * columns, width - columns)
            values = jax.lax.dynamic_slice_in_dim(rows, offset, columns, axis=1)
            initial = jax.lax.dynamic_slice_in_dim(
                base, offset, columns, axis=1
            ).astype(dtype)
            summed = initial.at[destinations].add(values.astype(dtype), mode="drop")
            return jax.lax.dynamic_update_slice_in_dim(
                result, summed.astype(base.dtype), offset, axis=1
            )

        tiles = (width + columns - 1) // columns
        return cast(jax.Array, jax.lax.fori_loop(0, tiles, sum_columns, base))

    answers = base.astype(dtype)
    target = max(base.size, VALUES_PER_SCATTER)
    blocks = min(_MAX_SCATTERS, max(1, round(rows.size / target)))
    size = max(1, (len(rows) + blocks - 1) // blocks)
    for start in range(0, len(rows), size):
        ids = destinations[start : start + size]
        updates = rows[start : start + size].astype(dtype)
        answers = answers.at[ids].add(updates, mode="drop")
    return answers.astype(base.dtype)


def zeros_after(rows: jax.Array, shape: tuple[int, ...]) -> tuple[jax.Array, jax.Array]:
    """Tie a zero buffer to the rows that will use it.

    XLA can fill several independent buffers together. That can keep all
    the empty buffers alive at once. Use both returned arrays to give XLA
    a chance to reuse storage from earlier rounds.

        rows, answers = zeros_after(rows, (n_tokens, width))
        return sum_rows(answers, token_ids, rows)

    Args:
        rows: Input to the operation that needs the zero buffer.
        shape: Dimensions of the new buffer.

    Returns:
        The input rows and a zero array of the requested shape, both
        with the input dtype.
    """
    rows, zero = jax.lax.optimization_barrier(  # type: ignore[no-untyped-call]
        (rows, jnp.zeros_like(rows, shape=()))
    )
    return rows, jnp.broadcast_to(zero, shape)


@dataclass(frozen=True)
class ExpertExchange:
    """Send tokens to the devices that run their experts, then bring the answers back.

    A token can pick several experts. If two of them live on the same device,
    that device needs just one copy of the token. It runs both experts, weights
    their answers and adds them together. The device that started with the token
    then adds up the answers from all the devices it sent the token to.

    Inside a JAX `shard_map`, call `dispatch(x)` to get the tokens your
    device needs. Run your experts on those tokens. Call `combine(answers)`
    to return their weighted answers in the original token order.

    Example:
        Device 0 owns experts 0 and 1. Device 1 owns experts 2 and 3.
        Each device starts with two tokens. Each token picks two experts.

            Token   Starts on   Picks     Devices that need a copy
              A         0       2, 3      1
              B         0       1, 2      0 and 1
              C         1       0, 1      0
              D         1       0, 3      0 and 1

        Follow A and B from device 0. Both of A's experts live on device 1,
        so A crosses the network once. B's experts live on different devices.
        Device 0 keeps B for expert 1 and sends a copy to device 1 for expert 2.

        The router gives each sender one row of expert IDs per token. Here
        is how device 0 decides where to send A and B.

            import jax
            import jax.numpy as jnp
            from theseus.model.moe.utils import ExpertExchange

            expert_ids = jnp.array([[2, 3], [1, 2]])  # A, B
            on_device_0 = jnp.isin(expert_ids, jnp.array([0, 1]))
            on_device_1 = jnp.isin(expert_ids, jnp.array([2, 3]))
            choices = jnp.stack([on_device_0, on_device_1])

            # choices[destination, token, choice] tells us who runs each expert.
            # A destination needs the token if it runs either choice (axis 2).
            send = choices.any(axis=2)
            # [[False, True],   device 0 needs B
            #  [True,  True]]   device 1 needs A and B

        Device 1 does the same for C and D. Both devices now exchange
        their choice tables, then their token embeddings. On device 1,
        the entry for A is [True, True] and the entry for B is [False, True].
        That tells the device to run both choices for A and only B's second
        choice.

        This code runs inside a JAX `shard_map`. Use the name you gave
        the mesh axis connecting the devices. We called ours `"experts"`.

            axis = "experts"
            local_choices = jax.lax.all_to_all(
                choices, axis,
                split_axis=0,   # Send one row to each destination.
                concat_axis=0,  # Stack received rows in sender order.
            )
            exchange = ExpertExchange((axis,), send, local_choices)
            rows = exchange.dispatch(tokens)

        The token rows stay in their original order within each sender's
        block. A dash marks a position filled with zeros.

                            From device 0   From device 1
            On device 0         -, B            C, D
            On device 1         A, B            -, D

        Run the selected experts and weight their outputs with the router
        scores. For A, device 1 adds both weighted outputs into A's one
        slot in `answers`. For B, each device fills its own B slot.

            result = exchange.combine(answers)

        Device 0 gets A's answer from device 1. For B, `combine` adds the
        two devices' contributions. The output order is A, B on device 0
        and C, D on device 1.

    Note:
        Equivalent JAX pseudocode for the transfers on device 0 follows.
        Device 1 uses C and D and its own destinations. Both devices call
        the same collectives. Unused answer slots contain zeros.

            A, B = tokens
            empty = jnp.zeros_like(A)
            outgoing = jnp.array([
                [empty, B],  # To device 0
                [A, B],      # To device 1
            ])
            rows = jax.lax.all_to_all(outgoing, axis, split_axis=0, concat_axis=0)

            # The caller fills the weighted answers in the same slots.
            returned = jax.lax.all_to_all(answers, axis, split_axis=0, concat_axis=0)
            result = returned.sum(axis=0)  # Sum across devices for each token.

    Attributes:
        axes: Names of the mesh axes that divide the experts among devices.
        send: Boolean mask [destinations, tokens]. True sends this token to
            the destination, regardless of how many experts it picked there.
        local_choices: Boolean mask [senders, tokens, choices]. True means
            this device runs that choice. Each choice has at most one owner.
            For each sender and token, at least one choice must be True if
            and only if the sender marked this destination in `send`.

    Raises:
        ValueError: The mask shapes disagree with each other or the mesh.
        TypeError: Either mask has a non-boolean dtype.
    """

    axes: tuple[str, ...]
    send: jax.Array
    local_choices: jax.Array

    def __post_init__(self) -> None:
        if self.send.dtype != jnp.bool_ or self.local_choices.dtype != jnp.bool_:
            raise TypeError("send and local_choices must be boolean masks")
        if (
            self.send.ndim != 2
            or self.send.shape[0] != jax.lax.axis_size(self.axes)
            or self.local_choices.ndim != 3
            or self.local_choices.shape[:2] != self.send.shape
            or not self.local_choices.shape[2]
        ):
            raise ValueError("Expected one routing mask per peer and token")

    #### public methods ####

    def dispatch(self, tokens: jax.Array) -> jax.Array:
        """Send each token once to each device that needs it.

        Args:
            tokens: Input rows [tokens, width] on this device.

        Returns:
            Rows [senders, tokens, width]. A row is zero if none of this
            device's experts was selected for that token.

        Raises:
            ValueError: The input has a different token count from the mask.
        """
        if tokens.shape[:-1] != self.send.shape[1:]:
            raise ValueError("Expected [tokens, width] matching the send mask")
        # Send one contiguous block to each owner. Reorder just the
        # token numbers before reading the wider embedding rows.
        rank = jnp.cumsum(self.send, dtype=jnp.int32).reshape(self.send.shape) - 1
        destination = jnp.where(self.send, rank, self._capacity)
        ids = (
            jnp.zeros(self._capacity, jnp.int32)
            .at[destination]
            .set(jnp.arange(len(tokens)), mode="drop", unique_indices=True)
        )
        dispatch, combine = self._routes()
        packed = self.exchange_blocks(
            self.axes, tokens[ids], self.send.size, dispatch, combine
        )
        return packed[self._order]

    def combine(self, answers: jax.Array) -> jax.Array:
        """Return weighted answers to the original senders and sum across devices.

        Args:
            answers: Local answers [senders, tokens, width] in dispatch order.
                Sum the weighted outputs of all selected local experts first.

        Returns:
            An array [tokens, width] in the original token order on this
            device. Tokens with no selected expert get zero.

        Raises:
            ValueError: The sender or token count differs from the mask.
        """
        if answers.shape[:-1] != self.send.shape:
            raise ValueError("Expected [senders, tokens, width] in dispatch order")
        shape = (self.send.size, answers.shape[-1])
        packed = jnp.zeros_like(answers, shape=shape)
        packed = packed.at[self._order].set(answers, unique_indices=True)
        dispatch, combine = self._routes()
        returned = self.exchange_blocks(
            self.axes, packed, self._capacity, combine, dispatch
        )

        peers, tokens = self.send.shape
        slots = min(peers, self.local_choices.shape[-1])
        # Count contributors separately for each token. If only devices 2
        # and 7 used it, their answers occupy slots 0 and 1. Reorder indices
        # first so the sum reads at most one row per choice.
        slot = jnp.where(
            self.send, jnp.cumsum(self.send, axis=0, dtype=jnp.int32) - 1, slots
        )
        rank = jnp.cumsum(self.send, dtype=jnp.int32).reshape(self.send.shape) - 1
        ids = jnp.full((slots, tokens), self._capacity, jnp.int32)
        ids = ids.at[slot, jnp.arange(tokens)].set(
            rank, mode="drop", unique_indices=True
        )
        return (
            returned.at[ids]
            .get(mode="fill", fill_value=0, unique_indices=True)
            .sum(axis=0)
        )

    #### packed transfers ####

    @staticmethod
    def buffer_rows(required: int) -> int:
        """Reserve enough rows to transfer every token in a block.

        Args:
            required: Number of rows, including any routing table.

        Returns:
            On TPU, the next multiple of eight rows, including an exact
            fit. For example, `ExpertExchange.buffer_rows(9)` gives 16.
            Other devices use the requested row count.
        """
        device = jax.sharding.get_abstract_mesh().abstract_device
        if device is not None and device.platform == "tpu":
            return required + (-required % _TPU_TILE_ROWS)
        return required

    @property
    def _order(self) -> jax.Array:
        """Map each sender and token to one row of the packed dispatch."""
        keep = self.local_choices.any(axis=-1)
        rank = jnp.cumsum(keep, axis=1, dtype=jnp.int32)
        # For [True, False, True], pack the last token into slot 1. The
        # skipped middle token gets slot 2 so the mapping stays invertible.
        unused = jnp.arange(keep.shape[1]) - rank
        offset = jnp.arange(len(keep))[:, None] * keep.shape[1]
        index = jnp.where(keep, rank - 1, keep.sum(axis=1, keepdims=True) + unused)
        return offset + index

    @property
    def _capacity(self) -> int:
        """Reserve one copy per selected owner, bounded by the choice count."""
        peers, tokens = self.send.shape
        return min(peers, self.local_choices.shape[-1]) * tokens

    def _routes(self) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
        """Describe each block by its start and length at both endpoints."""
        peers, tokens = self.send.shape
        send = self.send.sum(axis=1, dtype=jnp.int32)
        receive = self.local_choices.any(axis=-1).sum(axis=1, dtype=jnp.int32)
        source = jnp.cumsum(send) - send
        # Tell each owner where to return its block in the sender's buffer.
        starts = jax.lax.all_to_all(  # type: ignore[no-untyped-call]
            source, self.axes, split_axis=0, concat_axis=0
        )
        sender = jax.lax.axis_index(self.axes)
        destination = jnp.full(peers, sender * tokens, jnp.int32)
        dispatch = (source, send, destination, receive)
        combine = (jnp.arange(peers) * tokens, receive, starts, send)
        return dispatch, combine

    #### device transfers ####

    @staticmethod
    def exchange_blocks(
        axes: tuple[str, ...],
        rows: jax.Array,
        capacity: int,
        route: tuple[jax.Array, ...],
        reverse: tuple[jax.Array, ...],
        *,
        output: jax.Array | None = None,
    ) -> jax.Array:
        """Send contiguous blocks of rows and send their gradients back.

        Use this inside a shard map when both endpoints already know
        where each block goes. For example, if one block starts at row
        4, has length 2 and lands at row 1, the peer receives `rows[4:6]`
        in slots 1 and 2. Its gradients for those slots return to rows
        4 and 5 on this device.

        Args:
            axes: Mesh axes connecting senders and receivers.
            rows: Local input shaped [source rows, features].
            capacity: Number of rows in this device's receive buffer.
            route: Four integer vectors in peer order. They give the local
                start, outgoing length, remote start and incoming length
                for each block. All offsets and lengths count whole rows.
                Peers must agree on lengths and write disjoint ranges.
            reverse: The same four vectors for the return trip, computed
                from this device's incoming blocks.
            output: Optional scratch buffer shaped [capacity, features].
                Unwritten rows keep their previous values. This argument
                receives no gradient. When reusing it across rounds,
                return each row's gradient through the round that wrote it.

        Returns:
            Received rows shaped [capacity, features]. Without a supplied
            buffer, unwritten rows are zero.
        """

        @jax.custom_vjp
        def exchange(
            x: jax.Array,
            route: tuple[jax.Array, ...],
            reverse: tuple[jax.Array, ...],
            seed: jax.Array | None,
        ) -> jax.Array:
            return ExpertExchange._transfer(axes, x, capacity, *route, output=seed)

        def forward(
            x: jax.Array,
            route: tuple[jax.Array, ...],
            reverse: tuple[jax.Array, ...],
            seed: jax.Array | None,
        ) -> tuple[jax.Array, tuple[jax.Array, ...]]:
            return exchange(x, route, reverse, seed), reverse

        def backward(
            reverse: tuple[jax.Array, ...], grad: jax.Array
        ) -> tuple[jax.Array, None, None, None]:
            # The seed is scratch. Pending inputs receive their gradients
            # through their own dispatch when the caller reverses that round.
            return (
                ExpertExchange._transfer(axes, grad, len(rows), *reverse),
                None,
                None,
                None,
            )

        exchange.defvjp(forward, backward)
        # Replicas can route the same row to different experts. Tell shard_map
        # which devices can disagree so it sums their gradients on the way back.
        routing_axes = set(axes)
        for table in (*route, *reverse):
            routing_axes.update(jax.typeof(table).mat.varying)
        replicas = tuple(sorted(routing_axes - jax.typeof(rows).mat.varying))
        rows = jax.lax.pcast(rows, replicas, to="varying")
        return exchange(rows, route, reverse, output)

    @staticmethod
    def _transfer(
        axes: tuple[str, ...],
        rows: jax.Array,
        capacity: int,
        source: jax.Array,
        send: jax.Array,
        destination: jax.Array,
        receive: jax.Array,
        *,
        output: jax.Array | None = None,
    ) -> jax.Array:
        """Write the requested blocks, leaving other output rows untouched."""
        # The result inherits its destination's mesh type. Like the source
        # rows, the returned gradients can differ from one sender to the next.
        shape = (capacity, rows.shape[-1])
        device = jax.sharding.get_abstract_mesh().abstract_device
        if device is not None and device.platform == "tpu":
            # Keep the transfer in the same tiled layout as the gather.
            # A barrier on flat rows could transpose the whole packet
            # before the allocation and again before the send.
            rows = tile_rows(rows)
            if output is not None:
                output = tile_rows(output)
        if output is None:
            rows, output = zeros_after(rows, (capacity, *rows.shape[1:]))
        if device is not None and device.platform == "cpu":
            # CPU XLA lacks ragged all-to-all. Pad each peer's slice to the
            # smaller buffer, then write only the requested rows on arrival.
            offsets = jnp.arange(min(len(rows), capacity))
            ids = jnp.where(
                offsets < send[:, None], source[:, None] + offsets, len(rows)
            )
            padded = rows.at[ids].get(mode="fill", fill_value=0)
            # A peer can receive several consecutive blocks, one per expert.
            received, starts = jax.lax.all_to_all(  # type: ignore[no-untyped-call]
                (padded, destination), axes, split_axis=0, concat_axis=0, tiled=True
            )
            slots = jnp.where(
                offsets < receive[:, None], starts[:, None] + offsets, capacity
            )
            return output.at[slots].set(received, mode="drop", unique_indices=True)

        # The GPU transfer kernel assigns work by slice. Split a large
        # message across several programs without duplicating any rows.
        # Both ends see the same buffer shapes, even under uneven routing.
        values_per_peer = min(rows.size, output.size) // len(send)
        slices = min(_MAX_SLICES_PER_PEER, values_per_peer // _VALUES_PER_SLICE)
        if device is not None and device.platform == "gpu" and slices > 1:
            index = jnp.arange(slices, dtype=send.dtype)

            def partition(lengths: jax.Array) -> tuple[jax.Array, jax.Array]:
                # Seven rows across three slices gives lengths [3, 2, 2]
                # starting at rows [0, 3, 5] of the same block.
                count = lengths[:, None] // slices
                extra = lengths[:, None] % slices
                offset = count * index + jnp.minimum(extra, index)
                return offset, (count + (index < extra)).ravel()

            offsets, send = partition(send)
            _, receive = partition(receive)
            source = (source[:, None] + offsets).ravel()
            destination = (destination[:, None] + offsets).ravel()

        received = jax.lax.ragged_all_to_all(  # type: ignore[no-untyped-call]
            rows, output, source, send, destination, receive, axis_name=axes
        )
        return cast(jax.Array, received.reshape(shape))
