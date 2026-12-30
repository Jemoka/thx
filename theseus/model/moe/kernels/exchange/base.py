"""Place expert inputs on a mesh and differentiate a variable number of transfers."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property, partial
from math import ceil, log, prod, sqrt
from typing import Any

import jax
import jax.numpy as jnp
from jax.extend import core
from jax.sharding import PartitionSpec as P

from theseus.model.moe.ragged_vmap import Group, Split
from ..ragged_dot import RaggedDot


@dataclass(frozen=True)
class Exchange(ABC):
    """Run a packed projection on the devices that hold its expert weights.

    A sender starts with a sequence of tokens. An owner holds a consecutive
    range of experts. The same device can do both jobs. Use IndexedExchange
    on GPU or ContiguousExchange on TPU. Both take the same inputs.

    Attributes:
        project: A function called as
            `project(rows, sizes, permutation, positions, *parameters)`.
            `sizes` counts the choices for each local expert. When
            `permutation` is None, the rows already follow expert order.
            Otherwise unpack it as `read, write`. Choice i reads
            `rows[read[i]]` and writes its answer to slot `write[i]`.
            Several choices can read the same token. Return a matrix
            with one row per choice slot, including padding, and one
            column per output feature. The example in
            `theseus.model.moe.kernels.exchange` shows both layouts.
            `positions` gives each row's original position within its
            sender and expert, so replay can reproduce operations like
            dropout.
        answer: Shape and dtype of the output vector for a single token.
        batch: Mesh axes that split the senders, with one sender per rank.
        owners: Axes within `batch` that split the experts evenly.
        parameters: One pair per argument after the scores. The first item
            is Group(0) for a value per expert, Split(0) for a value per
            packed choice, or None for a shared value. The second item is
            the sender axis, or None if every sender uses the same array.
            For example, `(Group(0), None)` describes a matrix per expert
            shared by all senders.
    """

    project: Callable[..., jax.Array]
    answer: jax.core.ShapedArray | jax.ShapeDtypeStruct
    batch: tuple[str, ...]
    owners: tuple[str, ...]
    parameters: tuple[tuple[Group | Split | None, int | None], ...] = ()

    def __call__(
        self,
        x: jax.Array,
        counts: jax.Array,
        order: jax.Array,
        valid: jax.Array,
        scores: jax.Array,
        *params: jax.Array,
    ) -> jax.Array:
        """Route each choice and sum the answers for each original token.

        The first dimension counts senders. Every sender has the same
        number of token slots and choices per token, including padding.
        Keep choices in expert order, with all unused slots at the end.

        Args:
            x: Embeddings shaped [senders, tokens, inputs].
            counts: Nonnegative counts shaped [senders, experts]. Each
                row must sum to its sender's number of active choices.
            order: Integer permutation shaped [senders, tokens * choices].
                For each packed row, give its original zero-based index
                in the flattened [tokens, choices] table. Include padding
                in the permutation so all indices appear exactly once.
            valid: Boolean array shaped like `order`. True reads the token.
                False supplies a zero vector. An active expert can still
                add a bias to that vector.
            scores: Router weights in the same packed order as `order`.
            *params: Arrays described by `parameters`, in the same order.

        Returns:
            Weighted answers shaped [senders, tokens, outputs]. A sender
            with no active choices receives zeros.

        Raises:
            ValueError: The current device has no supported projection tile
                or the number of extra arrays differs from `parameters`.

        Note:
            Counts and permutations are trusted at runtime. Inconsistent
            counts, duplicate indices or indices outside the choice table
            give undefined results. Only reverse-mode derivatives are
            defined for the exchange.
        """
        mesh = jax.sharding.get_abstract_mesh()
        owners, batch = self.owners, self.batch
        parts = prod(mesh.shape[n] for n in owners)
        choices = order.shape[1] // x.shape[1]

        #### place the token rows and expert parameters ####

        sender = P(batch)  # type: ignore[no-untyped-call]
        # Give each data replica one copy of its weights. In reverse,
        # the transpose of this broadcast sums gradients across replicas
        # outside the manual exchange, where XLA can shard that reduction.
        specs = []
        operands = []
        for arg, (axis, example) in zip(params, self.parameters, strict=True):
            # An outer vmap can put the sender axis anywhere in an operand.
            if example is not None:
                arg = jnp.moveaxis(arg, example, 0)
            if isinstance(axis, Split):
                # A packed argument can be shared by all senders. Give
                # each sender its own view before sharding the batch.
                if example is None:
                    arg = jnp.broadcast_to(arg, (len(x), *arg.shape))
                specs.append(sender)
                operands.append(arg)
                continue
            groups = owners if isinstance(axis, Group) else ()
            replicas = tuple(name for name in batch if name not in groups)
            copies = prod(mesh.shape[name] for name in replicas)
            axes: list[tuple[str, ...] | None] = [replicas]
            if example is not None:
                axes.append(None)
            if groups:
                axes.append(groups)
            specs.append(P(*axes))  # type: ignore[no-untyped-call]
            operands.append(jnp.broadcast_to(arg, (copies, *arg.shape)))

        #### reserve space for one round ####

        local_experts = counts.shape[1] // parts

        # One sender always fits. For evenly distributed choices the
        # busiest of P owners typically needs about sqrt(N log P)
        # extra rows for N choices per sender. Reserve twice that
        # margin. It only changes how often we need another round.
        tile = RaggedDot.tile_size()
        if tile is None:
            raise ValueError("The local projection requires a supported device")
        margin = 2 * sqrt(order.shape[1] * log(parts))
        capacity = ceil((order.shape[1] + margin) / tile) * tile

        # Divide a round among the local experts. With K choices
        # per token, the round holds roughly K copies of a sender's
        # tokens. Use at least K shares so even a lone expert only
        # needs about one sender's worth of rows at a time.
        shares = max(local_experts, choices)
        replay_rows = tile * ceil(capacity / (shares * tile))

        local = jax.shard_map(
            partial(self.run, capacity=capacity, replay_rows=replay_rows),
            mesh=mesh,
            axis_names=set(batch),
            check_vma=False,
            in_specs=(sender, sender, sender, sender, sender, *specs),
            out_specs=sender,
        )
        return local(x, counts, order, valid, scores, *operands)

    #### one device ####

    @abstractmethod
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
        """Exchange rows inside the shard map created by calling this kernel.

        Args:
            x: Embeddings [1, tokens, inputs] for the local sender.
            counts: Local sender's choice counts [1, experts].
            order: Packed-to-original choice indices [1, tokens * choices].
            valid: True reads the token at the corresponding packed slot.
            scores: One weight per packed slot.
            *arguments: Local slices of the extra inputs.
            capacity: Maximum number of choices per owner in one round.
            replay_rows: Maximum rows for one expert during backward replay.

        Returns:
            Local weighted answers [1, tokens, outputs].
        """
        ...

    @cached_property
    def checkpointed(self) -> Callable[..., jax.Array]:
        """Keep projection results and recompute the operations between them.

        Returns:
            A function with the same arguments as `project`. Use this on
            the first pass. Replay calls `project` directly because it can
            differentiate one slice immediately.
        """
        return jax.checkpoint(
            self.project,
            prevent_cse=False,
            policy=lambda primitive, *args, **kwargs: primitive
            is core.primitives.custom_vjp_call_p,
        )

    def project_rounds(
        self,
        inputs: Any,
        layout: Any,
        chunks: jax.Array,
        compute: Callable[..., jax.Array],
        finish: Callable[..., jax.Array],
        backward: Callable[..., Any],
    ) -> jax.Array:
        """Run all rounds and save just the first round's backward pass.

        JAX cannot automatically reverse a loop with a dynamic trip
        count. Both transports save the first pullback. Each finishes
        and replays the remaining rounds in its own row order.

        Args:
            inputs: Token rows followed by the differentiable inputs for
                this transport.
            layout: Indices and offsets shared by all rounds.
            chunks: Number of rounds. Every participant runs at least one.
            compute: Runs one round as `compute(index, layout, inputs)`.
            finish: Runs any remaining rounds. It receives the inputs,
                layout, round count and first result, or None if the
                first round still needs to run.
            backward: Accepts the saved inputs, layout, count and first
                pullback as one tuple, followed by the output gradient.
                Returns the gradients for inputs, layout and count.

        Returns:
            The result of `finish`, with the transport's reverse rule.
        """
        accumulation = jnp.promote_types(self.answer.dtype, jnp.float32)

        @jax.custom_vjp
        def evaluate(inputs: Any, layout: Any, count: jax.Array) -> jax.Array:
            return finish(inputs, layout, count, None)

        def forward(inputs: Any, layout: Any, count: jax.Array) -> Any:
            # Several owners can contribute to the same token. Keep
            # the sum of their input gradients in at least FP32.
            tokens, *args = inputs
            promoted = tokens.astype(accumulation), *args
            initial, pullback = jax.vjp(partial(compute, 0, layout), promoted)
            answers = finish(inputs, layout, count, initial)
            return answers, (inputs, layout, count, pullback)

        evaluate.defvjp(forward, backward)
        return evaluate(inputs, layout, chunks)
