"""Send one copy of each token to every GPU that needs it.

A token A picks experts 2 and 3 on the same device. B picks expert 3.
Send two embeddings, A and B, and three records. Each record identifies
an embedding and its router score. The owner projects A for expert 2,
then A and B for expert 3. It adds A's two weighted answers together
before sending two vectors back.

    exchange = IndexedExchange(
        project=project, answer=answer, batch=("ep",), owners=("ep",)
    )
    y = exchange(x, counts, order, valid, scores)

The result has one vector per original token. The exchange package
example includes a complete projection and routing table.
"""

from collections.abc import Callable
from functools import partial
from math import ceil, prod
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp

from theseus.model.moe.ragged_vmap import Group, Split
from theseus.model.moe.utils import ExpertExchange, sum_rows, zeros_after
from ..project_combine import ProjectCombine
from .base import Exchange


# One score and the four bytes of a signed row number. BF16 represents
# every byte exactly, including when a sender has more than 256 rows.
_RECORD_WIDTH = 1 + jnp.dtype(jnp.int32).itemsize


class Blocks(NamedTuple):
    """Describe the rows that one device exchanges with each peer.

    All four arrays have one entry per peer in the same order.

    Attributes:
        rounds: Zero-based round when each block travels.
        starts: First row of each block in the local buffer.
        lengths: Number of rows, including the routing table if present.
        destinations: First row to write in the remote buffer.
    """

    rounds: jax.Array
    starts: jax.Array
    lengths: jax.Array
    destinations: jax.Array

    @staticmethod
    def record_indices(
        starts: jax.Array, choices: jax.Array, width: int
    ) -> tuple[jax.Array, jax.Array]:
        """Locate the token number and score for each choice.

        Args:
            starts: First row of the corresponding peer's block per choice.
            choices: Zero-based choice numbers within their blocks.
            width: Number of values in one row of the message.

        Returns:
            Row and column indices for every field. Use `rows[row, column]`
            to read the records, even when one spans two rows.
        """
        # A record can straddle two rows. Keep offsets relative to the
        # start of each block so large buffers need no flat index.
        field = choices[:, None] * _RECORD_WIDTH + jnp.arange(_RECORD_WIDTH)
        return starts[:, None] + field // width, field % width

    def without_headers(self, choices: jax.Array, width: int) -> "Blocks":
        """Skip the routing table when returning the answers.

        Args:
            choices: Number of choices in each peer's table.
            width: Number of values in an embedding row.

        Returns:
            Blocks that include only the embedding rows. Both endpoints
            advance by the space used for the table.
        """
        headers = (choices * _RECORD_WIDTH + width - 1) // width
        return Blocks(
            self.rounds,
            self.starts + headers,
            self.lengths - headers,
            self.destinations + headers,
        )

    def route(self, index: int | jax.Array, reverse: "Blocks") -> tuple[jax.Array, ...]:
        """Select the blocks for one call to ExpertExchange.exchange_blocks.

        Args:
            index: Zero-based round to run.
            reverse: Incoming blocks in the same peer order.

        Returns:
            Source offsets, outgoing lengths, destination offsets and
            incoming lengths. Blocks from other rounds have length zero.
        """
        send = jnp.where(self.rounds == index, self.lengths, 0)
        receive = jnp.where(reverse.rounds == index, reverse.lengths, 0)
        return self.starts, send, self.destinations, receive


class Schedule(NamedTuple):
    """Offsets and row numbers reused by the forward and reverse exchanges.

    Each pair of blocks describes the same traffic from the sender's
    and the owner's points of view. The first pair carries distinct
    tokens. The second carries extra inputs with one row per choice.

    Attributes:
        counts: Number of choices per sender and local expert.
        senders: Original sender number of each incoming block.
        outgoing: Embeddings and choice records sent to the owners.
        incoming: Embeddings and records received from the senders.
        extras: Additional packed inputs sent to the owners.
        restored: Additional inputs received from the senders.
        token_ids: Local token for each outgoing buffer row. The token
            count marks rows reserved for a table or padding.
        table_indices: Row and column indices for writing the records.
    """

    counts: jax.Array
    senders: jax.Array
    outgoing: Blocks
    incoming: Blocks
    extras: Blocks
    restored: Blocks
    token_ids: jax.Array
    table_indices: tuple[jax.Array, jax.Array]


class IndexedExchange(Exchange):
    """Run a projection that can read the same GPU token for several experts.

    Construct the kernel with a projection and the mesh axes described by
    Exchange. Calling it places the operands, runs the exchange and returns
    the weighted answers in the original token order. This implementation
    sends a token at most once to each owner, even if that owner runs
    several of the token's experts.
    """

    def run(
        self,
        x: jax.Array,
        counts: jax.Array,
        order: jax.Array,
        valid: jax.Array,
        scores: jax.Array,
        *arguments: jax.Array,
        capacity: int,
        replay_rows: int,
    ) -> jax.Array:
        """Send a table of choices followed by the distinct token rows.

        Args:
            x: One sender's embeddings [1, tokens, inputs].
            counts: Number of choices for each expert [1, experts].
            order: Original choice index for each packed row [1, slots].
            valid: True reads the token. False supplies a zero input.
            scores: Weight of each packed choice [1, slots].
            *arguments: Local split, grouped and shared operands.
            capacity: How many choices an owner can process in one round.
            replay_rows: Maximum rows to replay for one expert at a time.

        Returns:
            Weighted answers [1, tokens, outputs] on the original sender.
        """
        batch, owners = self.batch, self.owners
        parts = prod(jax.sharding.get_abstract_mesh().shape[n] for n in owners)
        choices = order.shape[1] // x.shape[1]
        local_experts = counts.shape[1] // parts
        output_shape = (x.shape[1], self.answer.shape[-1])
        accumulation = jnp.promote_types(self.answer.dtype, jnp.float32)

        rows, indices = x[0], order[0]
        width = rows.shape[-1]
        slots = jnp.arange(len(indices), dtype=jnp.int32)
        sizes = counts[0].reshape(parts, -1)
        totals = sizes.sum(axis=1)
        ends = jnp.cumsum(totals)
        starts = ends - totals
        owner = jnp.searchsorted(ends[:-1], slots, side="right", method="scan_unrolled")

        # Invert the sort to find one token's other choices. If two
        # choices go to the same owner, they share the first copy.
        inverse = jnp.zeros_like(indices).at[indices].set(slots, unique_indices=True)
        inverse = inverse.reshape(len(rows), choices)
        neighbors = inverse[indices // choices]
        same_owner = owner[neighbors] == owner[:, None]
        first = jnp.min(jnp.where(same_owner, neighbors, len(indices)), axis=1)
        active = slots < ends[-1]
        send = (slots == first) & active
        prefix = jnp.cumulative_sum(send.astype(jnp.int32), include_initial=True)

        #### pack each destination's choices before its tokens ####

        # Each message begins with a small table. For every choice,
        # tell the owner which token to read and what score to apply.
        # A negative row number means this expert should read zeros.
        # It may still return a nonzero answer if it has a bias.
        headers = (totals * _RECORD_WIDTH + width - 1) // width
        lengths = headers + prefix[ends] - prefix[starts]
        source = jnp.cumsum(lengths) - lengths
        local_id = headers[owner] + prefix[first] - prefix[starts[owner]]
        encoded = jnp.where(valid[0], local_id, ~local_id)
        digits = jax.lax.bitcast_convert_type(encoded, jnp.uint8)
        records = jnp.concatenate(
            (digits, scores[0, :, None]), axis=1, dtype=rows.dtype
        )

        # Each peer rounds its last partial header up to one full row.
        # The whole sender needs at most one token row per choice.
        max_headers = min(parts, len(indices)) + ceil(
            len(indices) * _RECORD_WIDTH / width
        )
        copies = min(parts, choices) * len(rows)
        # Keep only the token numbers between rounds. A number past
        # the last token leaves that row free for a table or padding.
        send_rows = ExpertExchange.buffer_rows(copies + max_headers)
        row_id = jnp.where(send, source[owner] + local_id, send_rows)
        token_ids = (
            jnp.full(send_rows, len(rows), jnp.int32)
            .at[row_id]
            .set(indices // choices, mode="drop", unique_indices=True)
        )
        addresses = Blocks.record_indices(
            jnp.where(active, source[owner], send_rows),
            slots - starts[owner],
            width,
        )

        #### schedule whole senders on each owner ####

        # Exchange fixed-size counts and offsets before moving any data.
        # A device sees only the counts for its own experts.
        sender_id = jnp.full(parts, jax.lax.axis_index(batch), jnp.int32)
        metadata = jnp.column_stack((sizes, source, lengths, starts, sender_id))
        table = jax.lax.all_to_all(  # type: ignore[no-untyped-call]
            metadata, owners, split_axis=0, concat_axis=0
        )
        sizes = table[:, :local_experts]
        remote, received, choice_starts, senders = table[:, local_experts:].T
        assigned = sizes.sum(axis=1)

        def pack(
            state: tuple[jax.Array, ...], counts: tuple[jax.Array, jax.Array]
        ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], jax.Array]:
            index, used, occupied = state
            new_choices, new_rows = counts
            full = used + new_choices > capacity
            index = index + full
            start = jnp.where(full, 0, used)
            base = jnp.where(full, 0, occupied)
            state = (index, start + new_choices, base + new_rows)
            return state, jnp.stack((index, start, base))

        # All senders participate in the same rounds, including those
        # with nothing to send. Tell each where its block will land.
        zero = jnp.zeros((), dtype=jnp.int32)
        _, schedule = jax.lax.scan(
            pack, (zero, zero, zero), (assigned, received), unroll=True
        )
        chunks = jax.lax.pmax(schedule[-1, 0], owners) + 1  # type: ignore[no-untyped-call]
        rounds, positions, bases = schedule.T
        send_round, place, dest = jax.lax.all_to_all(  # type: ignore[no-untyped-call]
            schedule, owners, split_axis=0, concat_axis=0
        ).T
        outgoing = Blocks(send_round, source, lengths, dest)
        incoming = Blocks(rounds, bases, received, remote)
        # An extra Split argument has its own row for every choice.
        extras = Blocks(send_round, starts, totals, place)
        restored = Blocks(rounds, positions, assigned, choice_starts)
        routing = Schedule(
            sizes,
            senders,
            outgoing,
            incoming,
            extras,
            restored,
            token_ids,
            addresses,
        )
        inputs = (rows, records, tuple(arg[0] for arg in arguments))

        # As on the sender, leave room for headers. One extra row at
        # the end stays zero for choices with a masked input.
        tokens = min(parts * len(rows), capacity)
        max_headers = min(parts, capacity) + ceil(capacity * _RECORD_WIDTH / width)
        reserved = ExpertExchange.buffer_rows(tokens + max_headers + 1)
        exchange = partial(ExpertExchange.exchange_blocks, owners)
        prepare = partial(
            self.prepare_round,
            exchange=exchange,
            capacity=capacity,
            reserved=reserved,
        )

        def compute(index: int | jax.Array, layout: Schedule, inputs: Any) -> jax.Array:
            (rows, scores, values), plan = prepare(index, layout, inputs)
            counts, read, order, positions, output, reply, reverse = plan

            arguments = (rows, counts, (read, order), positions, *values)
            weighted = ProjectCombine.weight_answers(
                self.checkpointed(*arguments), scores
            )

            # Several choices can use the same token on this device.
            # Add in FP32 before rounding the one answer we send back.
            answers = jnp.zeros((reserved, weighted.shape[-1]), weighted.dtype)
            answers = sum_rows(answers, output, weighted)
            returned = exchange(answers, send_rows, reply, reverse)
            # Replies for the same token can arrive in different
            # rounds. Add them in FP32 and round once at the end.
            result = jnp.zeros(output_shape, accumulation)
            return sum_rows(result, layout.token_ids, returned)

        def finish(
            inputs: Any,
            layout: Schedule,
            count: jax.Array,
            first: jax.Array | None,
        ) -> jax.Array:
            # In training the first round already ran to save its pullback.
            start = 0 if first is None else 1
            initial = jnp.zeros(output_shape, accumulation) if first is None else first

            def add(index: jax.Array, answers: jax.Array) -> jax.Array:
                return answers + compute(index, layout, inputs)

            return cast(jax.Array, jax.lax.fori_loop(start, count, add, initial))

        def backward(saved: Any, grad: jax.Array) -> Any:
            inputs, layout, count, first = saved

            # Only overflow needs replay. Work on one expert's gradient
            # at a time instead of allocating a second copy of every matrix.
            axes = tuple(
                axis if example is None else Split(0)
                for axis, example in self.parameters
            )
            add = partial(
                self.reverse_round,
                prepare=prepare,
                exchange=exchange,
                axes=axes,
                inputs=inputs,
                layout=layout,
                replay_rows=replay_rows,
                grad=grad.astype(self.answer.dtype),
            )
            (initial,) = first(grad)
            dx, ds, updates = jax.lax.fori_loop(1, count, add, initial)
            return (dx.astype(rows.dtype), ds, updates), None, None

        answers = self.project_rounds(
            inputs, routing, chunks, compute, finish, backward
        )
        return answers.astype(self.answer.dtype)[None]

    def prepare_round(
        self,
        index: int | jax.Array,
        layout: Schedule,
        inputs: tuple[jax.Array, jax.Array, tuple[jax.Array, ...]],
        *,
        exchange: Callable[..., jax.Array],
        reserved: int,
        capacity: int,
    ) -> tuple[Any, ...]:
        """Dispatch one round and locate every assignment on its expert owner.

        Counts [[2, 1], [1, 1]] mean sender A has rows A0, B0, C1 and
        sender B has D0, E1. The digit is the expert. Project A0, B0, D0
        together, then C1, E1. Restore sender order before weighting.

        Args:
            index: Round number, starting at zero.
            layout: The schedule shared by dispatch and return.
            inputs: Embeddings, choice records and the remaining operands.
            exchange: Block transfer bound to the expert mesh axes.
            reserved: Receive rows including headers and a final zero row.
            capacity: Maximum number of choices in this round.

        Returns:
            The received rows, scores and projection arguments, followed
            by the local counts, read and write indices, original positions
            and routes needed to return answers and gradients.
        """
        sizes, senders = layout.counts, layout.senders
        outgoing, incoming = layout.outgoing, layout.incoming
        extras, restored = layout.extras, layout.restored
        tokens, records, weights = inputs
        # Use the original token precision for both transfers. The sender
        # and the owner each accumulate their local sums in FP32.
        payload = tokens.at[layout.token_ids].get(mode="fill", fill_value=0)
        payload = payload.astype(records.dtype)
        # Peers occupy consecutive blocks. Within each block we write the
        # fields in row order. Padding follows the last block, so XLA can
        # skip sorting the fields again before it writes the table.
        payload = payload.at[layout.table_indices].set(
            records, mode="drop", indices_are_sorted=True, unique_indices=True
        )

        dispatch = outgoing.route(index, incoming)
        reverse = incoming.route(index, outgoing)
        rows = exchange(payload, reserved, dispatch, reverse)
        active = incoming.rounds == index

        # Count in sender order and read by column to group the experts.
        parts = len(sizes)
        counts = jnp.where(active[:, None], sizes, 0)
        starts = jnp.cumsum(counts.ravel()).reshape(counts.shape) - counts
        lengths = counts.T.ravel()

        # Locate each row in expert order. In the example above the
        # segments end at [2, 3, 4, 5]. Searching the first three
        # boundaries maps the five rows to segments [0, 0, 1, 2, 3].
        slots = jnp.arange(capacity)
        boundaries = jnp.cumsum(lengths)
        segment = jnp.searchsorted(
            boundaries[:-1], slots, side="right", method="scan_unrolled"
        )
        peer = segment % parts
        expert = segment // parts
        offsets = boundaries - lengths

        # Restore the sender order as the projection writes each row.
        # Leave unused slots in place so every write is unique.
        active = slots < boundaries[-1]
        dest = starts[peer, expert] + slots - offsets[segment]
        dest = jnp.where(active, dest, slots)
        positions = dest - starts[peer, expert]

        # Read each sender's table. Inverting the sign encoding recovers
        # the destination for the answer, even for a masked input.
        sender = jnp.searchsorted(
            starts[1:, 0], slots, side="right", method="scan_unrolled"
        )
        row = jnp.where(active, slots - starts[sender, 0], 0)
        base = incoming.starts[sender]
        records = rows[Blocks.record_indices(base, row, rows.shape[1])]
        codes = jax.lax.bitcast_convert_type(
            records[:, :-1].astype(jnp.uint8), jnp.int32
        )
        source = base + jnp.where(codes >= 0, codes, ~codes)
        read = jnp.where(active & (codes >= 0), source, len(rows) - 1)[dest]
        extra_dispatch = extras.route(index, restored)
        extra_return = restored.route(index, extras)

        # Each assignment still uses its original sender's key and
        # its position within that sender's group, even across chunks.
        values = []
        for w, (axis, example) in zip(weights, self.parameters, strict=True):
            if isinstance(axis, Split):
                data = exchange(
                    w.reshape(len(w), -1), capacity, extra_dispatch, extra_return
                )
                values.append(data[dest].reshape(capacity, *w.shape[1:]))
            elif example is None:
                values.append(w)
            elif isinstance(axis, Group):
                values.append(w[senders[peer], expert])
            else:
                values.append(w[senders[peer]])
        output = jnp.where(active, source, len(rows))
        score = jnp.where(active, records[:, -1], 0)

        # Send just the answers back. The transpose of the original
        # dispatch still needs the table for the router score gradients.
        sent = incoming.without_headers(restored.lengths, payload.shape[1])
        received = outgoing.without_headers(extras.lengths, payload.shape[1])
        reply = sent.route(index, received)
        reverse = received.route(index, sent)
        plan = (counts.sum(axis=0), read, dest, positions, output, reply, reverse)
        return (rows, score, tuple(values)), plan

    def reverse_round(
        self,
        index: jax.Array,
        total: Any,
        *,
        prepare: Callable[..., Any],
        exchange: Callable[..., jax.Array],
        axes: tuple[Split | Group | None, ...],
        inputs: Any,
        layout: Schedule,
        replay_rows: int,
        grad: jax.Array,
    ) -> Any:
        """Recompute one overflow round, finishing one expert at a time.

        Args:
            index: Round number. Replay starts at one because the first
                round already has a saved backward pass.
            total: Accumulated gradients for tokens, records and parameters.
            prepare: This kernel's prepare_round with buffer sizes bound.
            exchange: Block transfer bound to the expert mesh axes.
            axes: How each parameter is read in the local projection.
            inputs: Original token rows, records and parameters.
            layout: The same schedule used in the forward pass.
            replay_rows: Maximum rows to differentiate together.
            grad: Gradients of the final answers [tokens, outputs].

        Returns:
            The three accumulated gradients including this round.
        """
        previous_rows, previous_records, previous = total
        tokens, records, args = inputs
        promoted = tokens.astype(previous_rows.dtype), records, args
        (rows, scores, values), send_back, plan = jax.vjp(
            partial(prepare, index, layout), promoted, has_aux=True
        )
        counts, read, order, positions, output, reply, reverse = plan
        expanded = grad.at[layout.token_ids].get(mode="fill", fill_value=0)
        received = exchange(expanded, len(rows), reverse, reply)

        # A busy expert can take several passes. Each starts at the
        # first row that still needs a gradient.
        ends = jnp.cumsum(counts)
        capacity = len(scores)
        slots = jnp.arange(replay_rows)

        def visit(state: Any) -> Any:
            start, dx, ds, grads = state
            expert = jnp.searchsorted(ends, start, side="right", method="scan_unrolled")
            # Finish this expert before rounding its matrix back to storage
            # precision. One expert can occupy many consecutive slices.
            partials = []
            for before, axis in zip(grads, axes, strict=True):
                if isinstance(axis, Group) and before.dtype != jax.dtypes.float0:
                    partials.append(
                        before[expert].astype(
                            jnp.promote_types(before.dtype, jnp.float32)
                        )
                    )
                else:
                    partials.append(before)

            def process_slice(state: Any) -> Any:
                start, dx, ds, grads = state
                size = jnp.minimum(ends[expert] - start, replay_rows)
                active = slots < size
                source = jnp.where(active, start + slots, 0)
                destination = order[source]
                tokens = jnp.where(active, output[destination], len(rows))
                upstream = received.at[tokens].get(mode="fill", fill_value=0)

                # Keep grouped parameters grouped, even for this single expert.
                # The original projection rules can then use the same kernels.
                selected = []
                for value, axis in zip(values, axes, strict=True):
                    if isinstance(axis, Split):
                        selected.append(value[source])
                    elif isinstance(axis, Group):
                        selected.append(value[expert][None])
                    else:
                        selected.append(value)

                def weighted(
                    x: jax.Array, score: jax.Array, *weights: jax.Array
                ) -> jax.Array:
                    y = self.project(
                        x, size[None], (slots, slots), positions[source], *weights
                    )
                    return ProjectCombine.weight_answers(y, score)

                # Gather just this slice. Differentiating the whole receive
                # buffer would allocate one full-size gradient per expert.
                ids = jnp.where(active, read[source], len(rows))
                selected_rows = rows.at[ids].get(mode="fill", fill_value=0)
                _, backward = jax.vjp(
                    weighted, selected_rows, scores[destination], *selected
                )
                dr, dw, *updates = backward(upstream)
                # Each expert reads its choices in order. Save one gradient
                # per choice, even when several choices read the same token.
                choices = jnp.where(active, source, capacity)
                dx = dx.at[choices].set(dr, mode="drop", unique_indices=True)

                # Each choice has a single gradient. An expert or shared
                # parameter can receive contributions from multiple passes.
                ids = jnp.where(active, destination, capacity)
                ds = ds.at[ids].set(dw, mode="drop", unique_indices=True)
                merged = []
                for before, change, axis in zip(grads, updates, axes, strict=True):
                    if before.dtype == jax.dtypes.float0:
                        merged.append(before)
                    elif isinstance(axis, Split):
                        merged.append(
                            before.at[choices].set(
                                change, mode="drop", unique_indices=True
                            )
                        )
                    elif isinstance(axis, Group):
                        merged.append(before + change[0])
                    else:
                        merged.append(before + change)
                return start + size, dx, ds, tuple(merged)

            start, dx, ds, totals = jax.lax.while_loop(
                lambda state: state[0] < ends[expert],
                process_slice,
                (start, dx, ds, tuple(partials)),
            )
            updated = []
            for before, after, axis in zip(grads, totals, axes, strict=True):
                if isinstance(axis, Group) and before.dtype != jax.dtypes.float0:
                    updated.append(before.at[expert].set(after.astype(before.dtype)))
                else:
                    updated.append(after)
            return start, dx, ds, tuple(updated)

        def empty(value: jax.Array) -> jax.Array:
            # Integer indices and random keys have no numerical gradient.
            return jnp.zeros(value.shape, jax.typeof(value).to_tangent_aval().dtype)

        # Split gradients live in a different row order on this device.
        # Keep previous gradients on the sender until we undo the exchange.
        running = tuple(
            empty(w)
            if isinstance(axis, Split)
            else (
                old.astype(jnp.promote_types(old.dtype, jnp.float32))
                if axis is None and old.dtype != jax.dtypes.float0
                else old
            )
            for w, old, axis in zip(values, previous, axes, strict=True)
        )
        # Keep per-choice gradients at input precision during replay.
        # The FP32 sum can reuse the receive buffer after the last expert.
        dx = jnp.zeros((capacity, rows.shape[1]), dtype=rows.dtype)
        initial = (0, dx, empty(scores), running)
        _, dx, ds, grads = jax.lax.while_loop(
            lambda state: state[0] < ends[-1], visit, initial
        )
        dx, zeros = zeros_after(dx, rows.shape)
        dx = sum_rows(zeros, read, dx)
        grads = tuple(
            value.astype(old.dtype)
            if axis is None and old.dtype != jax.dtypes.float0
            else value
            for old, value, axis in zip(previous, grads, axes, strict=True)
        )
        ((dx, drecords, updates),) = send_back((dx, ds, grads))
        result = tuple(
            old + new
            if isinstance(axis, Split) and new.dtype != jax.dtypes.float0
            else new
            for old, new, axis in zip(previous, updates, axes, strict=True)
        )
        return previous_rows + dx, previous_records + drecords, result
