"""Write each choice directly to its expert's rows on TPU.

Suppose one sender has token A for experts 2 and 3 and token B for
expert 3. Another sender has C for expert 2. The first sender writes
A to slots 0 and 2 and B to slot 3. The second writes C to slot 1.

    expert       2     3
    rows        A C   A B
    counts       2     2

The projection can read straight through this buffer. If only three
rows fit at once, run [A, C, A] first and [B] next. On the first
sender, the first reply fills both slots for A. The next fills the
remaining slot for B. The sender now applies the score of each choice.

    exchange = ContiguousExchange(
        project=project, answer=answer, batch=("ep",), owners=("ep",)
    )
    y = exchange(x, counts, order, valid, scores)

The result has one vector per original token. The exchange package
example includes a complete projection and routing table.
"""

from collections.abc import Callable
from functools import partial
from math import ceil, prod
from typing import Any, cast

import jax
import jax.numpy as jnp

from theseus.model.moe.ragged_vmap import Group, Split
from theseus.model.moe.utils import ExpertExchange, tile_rows
from ..project_combine import ProjectCombine
from .base import Exchange


class ContiguousExchange(Exchange):
    """Write each TPU choice directly into its expert's range of rows.

    Construct the kernel with a projection and the mesh axes described by
    Exchange. Calling it returns the weighted answers in token order.
    The owner gets consecutive rows for each expert. Each reply replaces
    its input on the sender, which still has the router scores.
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
        """Return each token's weighted sum on its original sender.

        Args:
            x: Embeddings [one sender, tokens, inputs].
            counts: Number of choices for each expert [1, experts].
            order: Original choice index for each packed row [1, slots].
            valid: True reads the token. False supplies a zero input.
            scores: Weight of each packed choice [1, slots].
            *arguments: Local split, grouped and shared operands.
            capacity: Number of consecutive choices per receive window.
            replay_rows: Maximum rows to replay for one expert at a time.

        Returns:
            Weighted answers shaped [one sender, tokens, outputs].
        """
        batch, owners = self.batch, self.owners
        parts = prod(jax.sharding.get_abstract_mesh().shape[n] for n in owners)
        choices = order.shape[1] // x.shape[1]
        local_experts = counts.shape[1] // parts
        exchange = partial(ExpertExchange.exchange_blocks, owners)

        #### exchange counts and write offsets ####

        rows, indices = x[0], order[0]
        slots = jnp.arange(len(indices), dtype=jnp.int32)
        inverse = jnp.zeros_like(indices).at[indices].set(slots, unique_indices=True)
        inverse = inverse.reshape(len(rows), choices)
        sizes = counts[0].reshape(parts, -1)
        starts = jnp.cumsum(counts[0]).reshape(sizes.shape) - sizes
        identity = jnp.full((parts, 1), jax.lax.axis_index(batch), jnp.int32)
        received = jax.lax.all_to_all(  # type: ignore[no-untyped-call]
            jnp.concatenate([sizes, starts, identity], axis=1),
            owners,
            split_axis=0,
            concat_axis=0,
        )
        incoming = received[:, :local_experts]
        remote = received[:, local_experts:-1]
        senders = received[:, -1]

        # Each row of incoming is one sender. Read by column to put
        # all the rows for one expert next to each other. Send each
        # sender the offset at which to write its part of that expert.
        end = jnp.cumsum(incoming.T.ravel()).reshape(incoming.T.shape).T
        start = end - incoming
        destinations = jax.lax.all_to_all(  # type: ignore[no-untyped-call]
            start, owners, split_axis=0, concat_axis=0
        )

        # Slice the receiver into equally sized windows. Even one very
        # busy expert can take several rounds without losing a token.
        maximum = jax.lax.pmax(end[-1, -1], owners)  # type: ignore[no-untyped-call]
        chunks = jnp.maximum(1, (maximum + capacity - 1) // capacity)
        active = slots < counts[0].sum()
        read = jnp.where(valid[0] & active, indices // choices, len(rows))
        # Store the same blocks from each endpoint's point of view.
        outgoing = sizes, starts, destinations
        received_blocks = incoming, start, remote
        layout = read, inverse, outgoing, received_blocks, senders

        # The input to the gather determines its gradient dtype. Keep
        # the sum across rounds in FP32 but transfer the original rows.
        accumulation = jnp.promote_types(rows.dtype, jnp.float32)
        inputs = (rows.astype(accumulation), tuple(arg[0] for arg in arguments))

        # Multiple choices can read the same token. Sum their
        # gradients through the inverse permutation, once per token.
        @jax.custom_vjp
        def gather(x: jax.Array, ids: jax.Array, inverse: jax.Array) -> jax.Array:
            x = x.astype(rows.dtype)
            # All masked choices read one zero row. Put it on the small
            # token table before making a copy for each choice.
            table = jnp.pad(x, ((0, 1), (0, 0)))
            copies = tile_rows(table)[ids]
            return copies.reshape(len(ids), x.shape[-1])

        def gather_fwd(x: jax.Array, ids: jax.Array, inverse: jax.Array) -> Any:
            return gather(x, ids, inverse), (ids, inverse)

        def gather_bwd(saved: Any, dout: jax.Array) -> Any:
            ids, inverse = saved
            active = ids[inverse] < len(rows)
            dx = tile_rows(dout)[inverse].sum(
                axis=1, dtype=accumulation, where=active[..., None, None]
            )
            return dx.reshape(len(inverse), dout.shape[-1]), None, None

        gather.defvjp(gather_fwd, gather_bwd)

        # Each slot holds the original token until its owner reads it,
        # then the reply. Count how many output elements can store the
        # input bytes exactly, even when the two dtypes differ.
        answer = self.answer
        width = answer.shape[-1]
        input_bytes = rows.shape[-1] * rows.dtype.itemsize
        input_words = ceil(input_bytes / answer.dtype.itemsize)
        padding = (
            input_words * answer.dtype.itemsize - input_bytes
        ) // rows.dtype.itemsize
        prepare = partial(
            self.prepare_round,
            capacity=capacity,
            gather=gather,
            exchange=exchange,
            input_words=input_words,
            input_dtype=rows.dtype,
        )

        #### project the received rows ####

        def compute(
            index: int | jax.Array,
            layout: Any,
            inputs: Any,
            previous: jax.Array | None = None,
        ) -> jax.Array:
            (packed, values), plan = prepare(index, layout, inputs, previous)
            groups, positions, dispatch, combine, peer, expert, senders, payload = plan
            selected = []
            for w, (axis, example) in zip(values, self.parameters, strict=True):
                if isinstance(axis, Split) or example is None:
                    selected.append(w)
                    continue

                # The transpose adds all rows using the same sender's
                # parameter. Keep that reduction in at least FP32.
                table = (
                    w.astype(jnp.float32)
                    if w.dtype in (jnp.bfloat16, jnp.float16)
                    else w
                )
                sender = senders[peer]
                if isinstance(axis, Group):
                    value = table[sender, expert]
                else:
                    value = table[sender]
                selected.append(
                    value.astype(w.dtype) if value.dtype != w.dtype else value
                )
            answers = self.checkpointed(
                packed, groups.sum(axis=0), None, positions, *selected
            )
            if previous is None:
                # Every active slot is overwritten before we read its
                # answer. The original dispatch carries the input gradient.
                pending = jax.lax.stop_gradient(payload)
                words = jnp.pad(pending, ((0, 0), (0, padding))).view(answer.dtype)
                extra = max(0, width - input_words)
                previous = jnp.pad(words, ((0, 0), (0, extra)))
            received = exchange(
                answers, len(indices), combine, dispatch, output=previous[:, :width]
            )
            # A wider input keeps its remaining columns on the sender.
            return jnp.concatenate((received, previous[:, width:]), axis=1)

        def finish(
            inputs: Any, layout: Any, count: jax.Array, first: jax.Array | None
        ) -> jax.Array:
            if first is None:
                first = compute(0, layout, inputs)
            shape = first.shape

            # Each choice belongs to exactly one window. A later reply
            # replaces its input slots and preserves earlier answers.
            def fill(index: jax.Array, packet: jax.Array) -> jax.Array:
                previous = packet.reshape(shape)
                return tile_rows(compute(index, layout, inputs, previous))

            packet = jax.lax.fori_loop(1, count, fill, tile_rows(first))
            return cast(jax.Array, packet).reshape(shape)

        #### replay only the overflow ####

        def backward(saved: Any, grad: jax.Array) -> Any:
            inputs, layout, count, first = saved
            replay = partial(
                self.reverse_round,
                replay_rows=replay_rows,
                inputs=inputs,
                layout=layout,
                grad=grad[:, :width],
                prepare=prepare,
                exchange=exchange,
            )
            ((dx, first_grads),) = first(grad)
            # Each expert owns one contiguous range of rows. When it
            # straddles windows, just one matrix per grouped weight
            # needs to keep its full precision between visits.
            gradients = []
            partials: list[jax.Array | None] = []
            for value, (axis, example) in zip(
                first_grads, self.parameters, strict=True
            ):
                # Shared parameters can contribute in every round.
                small = value.dtype in (jnp.bfloat16, jnp.float16)
                gradients.append(
                    value.astype(jnp.float32) if small and axis is None else value
                )
                if small and isinstance(axis, Group):
                    leading = 1 if example is None else 2
                    partials.append(jnp.zeros(value.shape[leading:], jnp.float32))
                else:
                    partials.append(None)
            # No partial sum is live until we visit the first overflow slice.
            initial = (dx, tuple(gradients), (-1, -1), tuple(partials))
            dx, grads, *_ = jax.lax.fori_loop(1, count, replay, initial)
            results = tuple(
                new.astype(old.dtype) if new.dtype != old.dtype else new
                for old, new in zip(first_grads, grads, strict=True)
            )
            return (dx, results), None, None

        packet = self.project_rounds(inputs, layout, chunks, compute, finish, backward)
        answers = packet[:, :width]
        weights = jnp.where(active, scores[0], 0)

        #### weight the answers on the sender ####

        # The sender already knows the score and token for each
        # choice, so neither has to travel with the embedding.
        @jax.custom_vjp
        def restore(
            values: jax.Array, inverse: jax.Array, indices: jax.Array
        ) -> jax.Array:
            dtype = jnp.promote_types(values.dtype, jnp.float32)
            result = values[inverse].sum(axis=1, dtype=dtype)
            return result.reshape(len(inverse), -1).astype(values.dtype)

        def restore_fwd(
            values: jax.Array, inverse: jax.Array, indices: jax.Array
        ) -> Any:
            return restore(values, inverse, indices), indices

        def restore_bwd(indices: jax.Array, grad: jax.Array) -> Any:
            return tile_rows(grad)[indices // choices], None, None

        restore.defvjp(restore_fwd, restore_bwd)
        # Keep each row in tiles while applying its score. Flattening
        # here can make XLA transpose the entire reply twice.
        weighted = ProjectCombine.weight_answers(tile_rows(answers), weights[:, None])
        return restore(weighted, inverse, indices)[None]

    def prepare_round(
        self,
        index: int | jax.Array,
        layout: Any,
        inputs: Any,
        packet: jax.Array | None = None,
        *,
        capacity: int,
        input_dtype: Any,
        input_words: int,
        gather: Callable[..., jax.Array],
        exchange: Callable[..., jax.Array],
    ) -> Any:
        """Send just the choices that fall in the current receive window.

        Args:
            index: Window number, starting at zero.
            layout: Token indices, inverse permutation, outgoing and incoming
                blocks and original sender numbers for the whole batch.
            inputs: Token rows and the remaining projection parameters.
            packet: Earlier replies and pending input rows, or None when
                gathering directly from the original tokens.
            capacity: Number of choices that fit in a receive window.
            input_dtype: Element type used to send the original embeddings.
            input_words: Width needed to store those bytes in the reply dtype.
            gather: Reads the original rows in packed order.
            exchange: Block transfer bound to the expert mesh axes.

        Returns:
            The rows and parameters for this projection, followed by the
            counts, positions, transfer offsets, sender and expert indices
            and original payload used to fill the reply buffer.
        """
        read, inverse, outgoing, received_blocks, senders = layout
        sizes, starts, destinations = outgoing
        incoming, start, remote = received_blocks
        parts = len(incoming)
        x, weights = inputs
        offset = index * capacity

        # Both endpoints intersect the same interval. The reverse
        # transfer uses the exact opposite source and destination.
        def intersect(
            base: jax.Array, length: jax.Array, origin: jax.Array
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            # For example, intersecting rows [2, 5) with [3, 6) skips
            # one source row and writes two rows at window offset zero.
            relative = base - offset
            first = jnp.clip(relative, 0, capacity)
            last = jnp.clip(relative + length, 0, capacity)
            skip = jnp.clip(-relative, 0, length)
            return (
                (origin + skip).ravel(),
                (last - first).ravel(),
                first.ravel(),
            )

        source, send, destination = intersect(destinations, sizes, starts)
        reply, receive, placed = intersect(start, incoming, remote)
        dispatch = (source, send, destination, receive)
        combine = (placed, receive, reply, send)
        if packet is None:
            payload = gather(x, read, inverse)
        else:
            pending = packet[:, :input_words].view(input_dtype)
            payload = pending[:, : x.shape[-1]]
        packed = exchange(payload, capacity, dispatch, combine)

        # A group belongs to the original sender. Number its rows from
        # the original start, even if an earlier window used some of
        # them. Dropout then draws the same key during replay.
        groups = receive.reshape(incoming.shape)
        lengths = groups.T.ravel()
        segments = jnp.repeat(
            jnp.arange(len(lengths)), lengths, total_repeat_length=capacity
        )
        peer, expert = segments % parts, segments // parts
        positions = offset + jnp.arange(capacity) - start[peer, expert]
        values = []
        for w, (axis, _) in zip(weights, self.parameters, strict=True):
            if isinstance(axis, Split):
                data = exchange(w.reshape(len(w), -1), capacity, dispatch, combine)
                values.append(data.reshape(capacity, *w.shape[1:]))
            else:
                values.append(w)
        plan = groups, positions, dispatch, combine, peer, expert, senders, payload
        return (packed, tuple(values)), plan

    def reverse_round(
        self,
        index: jax.Array,
        total: Any,
        *,
        inputs: Any,
        layout: Any,
        grad: jax.Array,
        replay_rows: int,
        prepare: Callable[..., Any],
        exchange: Callable[..., jax.Array],
    ) -> Any:
        """Replay an overflow round, updating one expert's gradients at a time.

        Sending the whole round before slicing keeps the transfer count
        independent of the number of experts. Consecutive rows for the
        same expert can come from different senders. Their original
        positions travel with them so replay uses the same random keys.

        Args:
            index: Window number. Replay starts at one because the first
                window already has a saved backward pass.
            total: Input and parameter gradients, the last expert and sender
                visited, and the partial sums for that expert's parameters.
            inputs: The original token rows and projection parameters.
            layout: The sender and owner offsets from the forward pass.
            grad: One output gradient per choice in packed order.
            replay_rows: Maximum rows to differentiate together.
            prepare: This kernel's prepare_round with buffer sizes bound.
            exchange: Block transfer bound to the expert mesh axes.

        Returns:
            Updated gradients, expert and sender indices, and partial sums
            to carry into the next window.
        """
        parameters = self.parameters
        previous_rows, previous, previous_group, partials = total
        # Only split parameters move between devices. Keep the other
        # gradients on the owner, independent of the dispatch transpose.
        tokens, arguments = inputs
        outgoing = tuple(
            w if isinstance(axis, Split) else None
            for w, (axis, _) in zip(arguments, parameters, strict=True)
        )
        (rows, received), send_back, plan = jax.vjp(
            partial(prepare, index, layout), (tokens, outgoing), has_aux=True
        )
        values = tuple(
            w if incoming is None else incoming
            for w, incoming in zip(arguments, received, strict=True)
        )
        groups, positions, dispatch, combine, peers, experts, senders, _ = plan
        upstream = exchange(grad, len(rows), dispatch, combine)
        ends = jnp.cumsum(groups.T.ravel()).reshape(groups.T.shape)
        separate_senders = any(
            example is not None and not isinstance(axis, Split)
            for axis, example in parameters
        )
        slots = jnp.arange(replay_rows)

        def visit(state: Any) -> Any:
            start, dx, grads, (last_expert, last_sender), sums = state
            expert, peer = experts[start], peers[start]
            sender = senders[peer]
            # Consecutive rows share an expert. If any parameter varies
            # by sender, stop at the end of this sender's block too.
            end = ends[expert, peer if separate_senders else -1]
            size = jnp.minimum(end - start, replay_rows)
            # Every valid row belongs to exactly one slice. Push the tail
            # beyond the buffer without repeating any destination.
            active = slots < size
            source = jnp.where(active, start + slots, 0)
            destination = jnp.where(active, start, len(rows)) + slots
            selected_rows = rows.at[destination].get(mode="fill", fill_value=0)
            dy = upstream.at[destination].get(mode="fill", fill_value=0)

            # Keep the leading group dimension even for one expert. The
            # original token program and projection rules can run unchanged.
            selected = []
            for value, (axis, example) in zip(values, parameters, strict=True):
                if isinstance(axis, Split):
                    selected.append(value[source])
                elif example is not None:
                    local = (
                        value[sender, expert]
                        if isinstance(axis, Group)
                        else value[sender]
                    )
                    selected.append(
                        jnp.broadcast_to(local, (replay_rows, *local.shape))
                    )
                elif isinstance(axis, Group):
                    selected.append(value[expert][None])
                else:
                    selected.append(value)

            def apply(x: jax.Array, *weights: jax.Array) -> jax.Array:
                return self.project(x, size[None], None, positions[source], *weights)

            _, backward = jax.vjp(apply, selected_rows, *selected)
            dr, *changes = backward(dy)
            dx = dx.at[destination].set(
                dr, mode="drop", indices_are_sorted=True, unique_indices=True
            )

            merged = []
            carried: list[jax.Array | None] = []
            for old, change, partial_sum, (axis, example) in zip(
                grads, changes, sums, parameters, strict=True
            ):
                if old.dtype == jax.dtypes.float0:
                    merged.append(old)
                    carried.append(None)
                    continue
                if isinstance(axis, Split):
                    merged.append(
                        old.at[destination].set(
                            change,
                            mode="drop",
                            indices_are_sorted=True,
                            unique_indices=True,
                        )
                    )
                    carried.append(None)
                    continue

                # Sender-specific parameters were expanded per token.
                # Grouped parameters shared by senders keep one leading
                # group axis even when the projection uses one expert.
                address: tuple[jax.Array, ...] = ()
                if example is not None:
                    address = (sender,)
                    mask = active.reshape(replay_rows, *([1] * (change.ndim - 1)))
                    change = change.sum(
                        axis=0,
                        dtype=jnp.promote_types(change.dtype, jnp.float32),
                        where=mask,
                    )
                elif isinstance(axis, Group):
                    change = change[0]
                if isinstance(axis, Group):
                    address += (expert,)

                # Each expert's rows are consecutive, even across windows.
                # Keep a wide sum until the parameter changes. A sender
                # change matters only for sender-specific weights.
                before = old[address]
                if partial_sum is not None:
                    same = expert == last_expert
                    if example is not None:
                        same &= sender == last_sender
                    before = jnp.where(same, partial_sum, before)
                updated = before + change
                carried.append(updated if partial_sum is not None else None)
                if address:
                    # Store every result so an empty final round needs no flush.
                    dimensions = (1,) * len(address) + updated.shape
                    origin = address + (0,) * updated.ndim
                    piece = updated.astype(old.dtype).reshape(dimensions)
                    merged.append(jax.lax.dynamic_update_slice(old, piece, origin))
                else:
                    merged.append(updated)
            return start + size, dx, tuple(merged), (expert, sender), tuple(carried)

        # Split gradients need to return to the sender before we add them.
        # Grouped and shared gradients stay on the owner throughout the loop.
        running = tuple(
            jnp.zeros(value.shape, jax.typeof(value).to_tangent_aval().dtype)
            if isinstance(axis, Split)
            else old
            for value, old, (axis, _) in zip(values, previous, parameters, strict=True)
        )
        initial = (0, jnp.zeros_like(rows), running, previous_group, partials)
        _, dx, grads, last_group, sums = jax.lax.while_loop(
            lambda state: state[0] < ends[-1, -1], visit, initial
        )
        returning = tuple(
            gradient if isinstance(axis, Split) else None
            for gradient, (axis, _) in zip(grads, parameters, strict=True)
        )
        ((dx, updates),) = send_back((dx, returning))
        result = []
        for old, new, current in zip(previous, updates, grads, strict=True):
            if new is None:
                result.append(current)
            elif old.dtype == jax.dtypes.float0:
                result.append(old)
            else:
                result.append(old + new)
        return previous_rows + dx, tuple(result), last_group, sums
