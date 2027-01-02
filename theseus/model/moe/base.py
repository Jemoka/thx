"""Send each token to its chosen experts, then add their weighted answers.

Each token takes one row per selected expert. Sorting these rows by expert
lets a busy expert use as many rows as it needs. No token loses a choice
when other tokens pick the same expert.

For example, a layer with three experts numbers them 0, 1 and 2.
The first token chooses experts 2 and 0. The second chooses experts 1
and 2. Expert 2 needs two rows, one for each token.

    import jax.numpy as jnp
    from theseus.model.moe import MoE

    layer = MoE(num_experts=3, experts_per_token=2)
    tokens = jnp.array([[1., 2.], [3., 4.]])
    choices = jnp.array([[2, 0], [1, 2]])
    weights = jnp.array([[0.6, 0.3], [0.7, 0.2]])

    packed, positions, scores, counts = layer.pack_and_sort(tokens, weights, choices)
    counts     # [1, 1, 2] in expert order
    positions  # [0, 1, 0, 1] in packed order
    scores     # [0.3, 0.7, 0.6, 0.2] in the same order

After the experts run, `combine` multiplies each answer by its score.
It adds rows 0 and 2 for the first token and rows 1 and 3 for the second.
"""

from collections.abc import Callable
from contextvars import ContextVar
from functools import cache
from typing import Any, ClassVar, cast

import flax.linen as nn
from flax.linen.spmd import with_logical_constraint
import jax
import jax.numpy as jnp
import numpy as np
from loguru import logger

from theseus.config import configure, field
from theseus.model.axes import Axes, get_local_size_for
from theseus.model.layers.mlp import MLP
from theseus.model.module import Module
from theseus.model.parameterization import ParameterGroup, parameterization
from .ragged_vmap import Group
from .ragged_vmap.linen import ragged_vmap


class MoE(Module):
    """Choose experts independently for each token with a learned router.

    By default each expert is an MLP. It receives one embedding vector and
    the `deterministic` keyword and returns a vector of the same width.
    To switch to a gated MLP, declare its configuration in `components()`
    and build the experts in `setup_experts()`. The router stays the same.

        from theseus.model.layers.mlp import QwenMLP

        class SwiGLUExperts(MoE):
            @classmethod
            def components(cls):
                return [QwenMLP]

            def setup_experts(self):
                return self.make_experts_with(QwenMLP)

    Customize the selection in `route()` and the network in `setup_experts()`.
    Many optimizations happen via Theseus FlexTape, which fuses the boundary
    of your suplied MLP and our code. This requires recognizing the routing core
    below, which we suggest you do not change. If you need to change the
    inputs to a core method, pass them to the implementation on `super()`.

    Attributes:
        num_experts: Number of distinct sets of expert parameters.
        experts_per_token: Number of experts that contribute to each token.
    """

    num_experts: int = field("architecture/moe/n_experts", default=8)
    experts_per_token: int = field("architecture/moe/n_experts_per_token", default=2)

    #### setup ####

    @classmethod
    def components(cls) -> list[type[Any]]:
        """Include the expert's fields in the model configuration.

        Returns:
            The list of configurable child module classes.
        """
        return [MLP]

    def setup_experts(self) -> Module:
        """Build one MLP per expert.

        Returns:
            A module that takes tokens sorted by expert and the count for
            each expert. Each MLP has its own parameters and dropout key.
        """
        return self.make_experts_with(MLP)

    def setup_router(self) -> nn.Dense:
        """Build the router.

        Returns:
            A linear layer that produces one logit per expert for each token.
        """
        return nn.Dense(
            self.num_experts,
            use_bias=False,
            param_dtype=self._param_dtype,
            dtype=self._activation_dtype,
            kernel_init=parameterization(
                nn.initializers.normal(0.02), group=ParameterGroup.ROUTER
            ),
        )

    def setup(self) -> None:
        """Register the experts and router as Flax submodules.

        Raises:
            ValueError: A token would select zero experts or more than exist.
        """
        if not 1 <= self.experts_per_token <= self.num_experts:
            raise ValueError("Expected 1 <= experts_per_token <= num_experts")
        self.experts = self.setup_experts()
        self.router = self.setup_router()

    #### routing ####

    def route(self, x: jax.Array, **kwargs: Any) -> tuple[jax.Array, jax.Array]:
        """Select the highest-scoring experts for each token.

        Args:
            x: Token embeddings shaped `[batch, length, width]`.
            **kwargs: The layer passes `padding_mask`, `deterministic` and any
                extra block arguments. The default router ignores them.
                For a per-token loss, `padding_mask` has shape `[batch, length]`
                with True for real tokens, or is None to keep every token.
                Use `deterministic` to disable routing noise at inference.

        Returns:
            A pair `(weights, expert_ids)`. Both arrays have shape
            `[batch, length, experts_per_token]`. Each floating-point
            weight goes with the integer expert ID at the same position.
            IDs start at zero and run through `num_experts - 1` across
            the whole layer, even when experts live on different devices.

            For example, if one token has weights `[0.6, 0.3]` and IDs
            `[2, 0]`, it gets 0.6 times expert 2's answer plus 0.3 times
            expert 0's answer. The default router takes probabilities
            from a softmax over all experts, so the selected weights can
            sum to less than one. Lower IDs win ties.

        Note:
            An override can return the choices in any order. A repeated
            ID contributes once per occurrence. Every choice for a real
            token needs a valid ID, even when its weight is zero. An ID
            outside the range, including `-1`, gives undefined behavior.

            Use `padding_mask` to exclude a token. The router receives a
            zero vector there. Return the usual number of choices with
            finite weights and finite derivatives. The layer discards them.
        """
        # Normalizing only the selected scores would give top-1 a constant weight.
        probabilities = jax.nn.softmax(self.router(x).astype(jnp.float32), axis=-1)
        # Sort each token locally. On a tensor-parallel mesh XLA can
        # gather the entire batch before running lax.top_k on a GPU.
        order = jnp.argsort(probabilities, descending=True, stable=True)
        ids = order[..., : self.experts_per_token]
        return jnp.take_along_axis(probabilities, ids, axis=-1), ids

    #### routing core ####

    def make_experts_with(self, expert: type[Module], **overrides: Any) -> Module:
        """Give each expert a copy of the same module with its own weights.

        Args:
            expert: Module class that processes one token.
            **overrides: Configuration fields to set on every copy, such as
                `intermediate_size` for the hidden width of an MLP.

        Returns:
            The configured module mapped over the packed tokens.

        Note:
            `Group(0)` stores the experts along the first axis of each
            parameter. The expert sees only its own slice of that parameter.
            The name `"tokens"` lets it call `axis_index("tokens")` to get
            the token's position within the group, starting at zero.
        """
        self._mark_core_call("make_experts_with")
        experts = ragged_vmap(
            expert,
            variable_axes={"params": Group(0)},
            split_rngs={"params": True, "dropout": True},
            shard_groups_by=Axes.N_EXPERT.value,
            shard_batch_by=Axes.BATCH.value,
            axis_name="tokens",
            axis_size=self.num_experts,
            metadata_params={"partition_name": Axes.N_EXPERT.value},
        )
        return cast(Module, configure(experts, **overrides))

    def pack_and_sort(
        self,
        x: jax.Array,
        weights: jax.Array,
        expert_ids: jax.Array,
        padding_mask: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Group one sender's tokens by expert, preserving order within a group.

        Args:
            x: Token embeddings shaped `[tokens, width]`.
            weights: Router weights shaped `[tokens, experts_per_token]`.
            expert_ids: Zero-based integer indices into the layer's experts,
                shaped like `weights`. Each weight applies to the expert at
                the same position. Valid IDs run from 0 to `num_experts - 1`.
            padding_mask: Boolean vector shaped `[tokens]`. True keeps a token.
                Omit the mask to keep every token.

        Returns:
            Packed embeddings, original token positions and weights, with
            one row per token and expert choice. The last result counts
            rows per expert. Padding rows come last and have zero weight.

        Note:
            Each device that provides part of the batch is a sender. A
            custom router must return valid expert indices for real tokens.
            Routing is undefined for out-of-range indices.
        """
        self._mark_core_call("pack_and_sort")
        # With 256 experts, a byte can name every expert but cannot
        # represent 256, the extra ID that puts padding after all of them.
        if np.iinfo(expert_ids.dtype).max < self.num_experts:
            expert_ids = expert_ids.astype(jnp.int32)
        if padding_mask is not None:
            expert_ids = jnp.where(
                padding_mask[..., None], expert_ids, self.num_experts
            )

        ids = expert_ids.ravel()
        order = jnp.argsort(ids, stable=True)
        counts = jnp.bincount(ids, length=self.num_experts)

        # Before sorting, each token occupied experts_per_token consecutive rows.
        token_ids = order // self.experts_per_token
        valid = ids[order] < self.num_experts
        packed = jnp.where(valid[:, None], x[token_ids], 0)
        scores = jnp.where(valid, weights.ravel()[order], 0)
        return packed, token_ids, scores, counts

    def combine(
        self,
        outputs: jax.Array,
        token_ids: jax.Array,
        weights: jax.Array,
    ) -> jax.Array:
        """Sum the weighted expert outputs for each token.

        Args:
            outputs: Packed answers shaped `[tokens * experts_per_token, width]`.
            token_ids: Original token position for each row of `outputs`.
            weights: Router weight for each row of `outputs`.

        Returns:
            A tensor shaped `[tokens, width]` with zeros at padding positions.
        """
        self._mark_core_call("combine")
        tokens = outputs.shape[0] // self.experts_per_token
        result = jnp.zeros((tokens, outputs.shape[-1]), dtype=outputs.dtype)
        weighted = outputs * weights[..., None].astype(outputs.dtype)
        return result.at[token_ids].add(weighted)

    def __call__(
        self,
        x: jax.Array,
        deterministic: bool = False,
        padding_mask: jax.Array | None = None,
        **kwargs: Any,
    ) -> jax.Array:
        """Route a batch of tokens to experts and combine their outputs.

        Args:
            x: Token embeddings shaped `[batch, length, width]`.
            deterministic: Disable dropout in the experts.
            padding_mask: Boolean array shaped `[batch, length]`. True marks
                a real token. By default all tokens are real.
            **kwargs: Extra block arguments passed through to `route()`.

        Returns:
            The weighted sum of expert outputs for each token, shaped like `x`.

        Raises:
            ValueError: The token, mask, route or expert output shapes disagree.

        Note:
            A sender pools its local sequences before running the experts.
            Changing how the batch is divided across devices can change
            token positions within an expert and therefore dropout masks.

            During training, `mutable=["aux"]` records one `expert_counts`
            vector per call. Entry `i` counts real tokens sent to expert
            `i` across all senders, counting repeated choices separately.
        """
        self._mark_core_call("__call__")
        if x.ndim != 3 or not all(x.shape):
            raise ValueError("Expected nonempty [batch, length, width] embeddings")
        batch, length, width = x.shape
        if padding_mask is not None:
            if padding_mask.shape != (batch, length):
                raise ValueError("Expected padding_mask shaped [batch, length]")
            # An unused embedding can still spoil the router's weight gradient.
            x = jnp.where(padding_mask[..., None], x, 0)

        weights, expert_ids = self.route(
            x, padding_mask=padding_mask, deterministic=deterministic, **kwargs
        )
        expected = (batch, length, self.experts_per_token)
        if weights.shape != expected or expert_ids.shape != expected:
            raise ValueError("Expected one weight and ID per token and expert choice")

        # Each sender sorts just its share of the batch. Pool all sequences
        # on that sender so each expert gets one consecutive run of tokens.
        local_batch = get_local_size_for(Axes.BATCH, batch)
        senders = batch // local_batch
        tokens_per_sender = local_batch * length
        route_shape = (senders, tokens_per_sender, self.experts_per_token)
        if padding_mask is not None:
            padding_mask = padding_mask.reshape(senders, tokens_per_sender)
        inputs, positions, scores, counts = jax.vmap(self.pack_and_sort)(
            x.reshape(senders, tokens_per_sender, width),
            weights.reshape(route_shape),
            expert_ids.reshape(route_shape),
            padding_mask,
        )
        if (
            self.is_mutable_collection("aux")
            and not self.is_initializing()
            and not deterministic
        ):
            # Packing already excluded padding from each sender's counts.
            self.sow("aux", "expert_counts", counts.sum(axis=0))

        # The sender needs its answers in the same order as its packed inputs.
        layout = (Axes.BATCH.value, None, Axes.N_EMBD.value)
        inputs = with_logical_constraint(inputs, layout)
        outputs = self.experts(inputs, deterministic=deterministic, group_sizes=counts)
        if outputs.shape != inputs.shape:
            raise ValueError("Each expert must return one vector of the input width")
        outputs = with_logical_constraint(outputs, layout)

        return jax.vmap(self.combine)(outputs, positions, scores).reshape(x.shape)

    #### override checks ####

    # Check the method body that Linen actually executes. Transforms such as
    # remat clone the layer, and jit can reuse a trace without calling Python.
    _pending_core_call: ClassVar[ContextVar[tuple[int, str] | None]] = ContextVar(
        "pending_moe_core_call", default=None
    )

    @nn.nowrap
    def _call_wrapped_method(
        self, fun: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Any:
        """Warn if an override returns without running the corresponding MoE method."""
        name = getattr(fun, "__name__", "")
        call: Callable[..., Any] = super()._call_wrapped_method
        key = (id(self), name)
        if (
            name not in ("make_experts_with", "pack_and_sort", "combine", "__call__")
            or getattr(type(self), name) is getattr(MoE, name)
            or self._pending_core_call.get() == key
        ):
            return call(fun, args, kwargs)

        # Nested overrides have their own checks. Calls up the same chain
        # of super() methods share the check started by the outermost one.
        token = self._pending_core_call.set(key)
        try:
            result = call(fun, args, kwargs)
            if self._pending_core_call.get() == key:
                self._warn_override(type(self).__qualname__, name)
            return result
        finally:
            self._pending_core_call.reset(token)

    @nn.nowrap
    def _mark_core_call(self, name: str) -> None:
        """Record that this layer reached the base implementation."""
        if self._pending_core_call.get() == (id(self), name):
            self._pending_core_call.set(None)

    @staticmethod
    @cache
    def _warn_override(layer: str, name: str) -> None:
        """Warn once per override, even when JAX traces many copies of the layer."""
        logger.warning(
            "MOE | {}.{}() skipped the base implementation. Overriding the MoE "
            "routing core can prevent Theseus FlexTape from optimizing expert dispatch. "
            "This leads to potentially extremely slow/large graphs being generated! "
            "Pass different inputs to super().{}() or leave the method unchanged.",
            layer,
            name,
            name,
        )
