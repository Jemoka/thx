"""
Thoughtbubbles: A GPT variant with token forking capability.
Extends GPT with branching/forking tokens based on learned scores.
"""

import math

import jax
import jax.numpy as jnp
import flax.linen as nn

from typing import Optional, Tuple, List, Any, Type

from theseus.model.parameterization import (
    ActivationGroup,
    ParameterGroup,
    parameterization,
    scale_activation,
)
from theseus.model.loss import cross_entropy
from theseus.model.models.base import GPT
from theseus.model.block.forking import (
    ThoughtBlock,
    ForkingBlock,
    RoPEThoughtBlock,
    RoPEForkingBlock,
)
from theseus.model.layers import LayerNorm
from theseus.model.axes import Axes

from theseus.base.axis import ShardingPlan
from theseus.config import field, configure


class Thoughtbubbles(GPT):
    """
    Thoughtbubbles model with token forking support.
    Extends GPT with the ability to fork tokens during processing.
    """

    max_block_size: int = field("architecture/max_block_size", default=1024)
    fork: List[int] = field(
        "architecture/fork",
        default_factory=lambda: [3, 6, 9],
    )

    #### sharding ####

    @property
    def sharding(self) -> ShardingPlan:
        base_sharding = super().sharding
        return ShardingPlan(
            tp=(*base_sharding.tp, (Axes.N_FORK.value, None)),
            zero=base_sharding.zero,
        )

    #### components ####

    @classmethod
    def components(cls) -> List[Type[Any]]:
        return [
            ThoughtBlock,
            RoPEThoughtBlock,
            ForkingBlock,
            RoPEForkingBlock,
            LayerNorm,
        ]

    #### instrumentation ####

    def flops(self, seq: int) -> float:
        # Sections 2.3 and 2.5 of Thoughtbubbles: fork up to the budget,
        # then average residuals back to the original length before the head.
        # https://arxiv.org/html/2510.00219v2
        length = seq
        budget = math.ceil(seq * self.max_block_size / self.block_size)
        total = 6.0 * seq * self.n_embd * self.vocab_size
        for block in self.blocks:
            if isinstance(block, ForkingBlock):
                total += block.flops(length, input_seq_len=seq)
                length = min(2 * length, budget)
            else:
                total += block.flops(length)
        return total

    #### setup ####

    def setup(self) -> None:
        assert self.vocab_size is not None
        assert self.block_size is not None

        # Keep the token table in float32 even with lower-precision parameters.
        self.wte: jax.Array = self.param(
            "wte",
            parameterization(
                nn.initializers.normal(stddev=0.02),
                group=ParameterGroup.TOKEN_EMBEDDING,
                axes=(Axes.VOCAB.value, Axes.N_EMBD.value),
            ),
            (self.vocab_size, self.n_embd),
            jnp.float32,
        )

        self.setup_positions()

        self.drop = nn.Dropout(rate=self.dropout)

        self.blocks = self.setup_blocks()
        self.setup_final_norm()

    def setup_blocks(self) -> list[ThoughtBlock]:
        """Use learned fork scores at the configured layers."""
        fork = RoPEForkingBlock if self.pos_embed == "rope" else ForkingBlock
        return self.setup_forking_blocks(fork)

    def setup_forking_blocks(self, fork: type[ForkingBlock]) -> list[ThoughtBlock]:
        """Interleave the selected fork operation with score-weighted blocks."""
        thought = RoPEThoughtBlock if self.pos_embed == "rope" else ThoughtBlock
        fork_layers = set(self.fork)
        return [
            configure(fork if i in fork_layers else thought)
            for i in range(self.n_layers)
        ]

    #### embed ####

    def embed(
        self,
        idx: jax.Array,
        deterministic: bool = False,
        *,
        padding_mask: Optional[jax.Array] = None,
        **kwargs: Any,
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        """
        Compute token embeddings and initialize forking state.
        Overrides GPT.embed to return forking state.
        """
        b, t = idx.shape

        # Add absolute input positions once, before any fork copies content.
        x = jnp.take(self.wte, idx, axis=0).astype(jnp.bfloat16)
        x = self.positions(x, padding_mask=padding_mask, **kwargs)
        x = self.drop(x, deterministic=deterministic)

        # Initialize forking state
        cumulative_scores = jnp.zeros((b, t), dtype=x.dtype)
        token_index = jnp.tile(jnp.arange(t), (b, 1))

        return x, cumulative_scores, token_index

    #### decode ####

    def decode(
        self,
        x: jax.Array,
        padding_mask: Optional[jax.Array] = None,
        deterministic: bool = False,
        **kwargs: Any,
    ) -> Any:
        """
        Process through transformer blocks with forking.
        Overrides GPT.decode to handle forking state.
        """
        cumulative_scores: jax.Array = kwargs["cumulative_scores"]
        token_index: jax.Array = kwargs["token_index"]
        input_seq_len: Optional[int] = kwargs.get("input_seq_len")

        for block in self.blocks:
            result = block(
                x,
                cumulative_scores=cumulative_scores,
                token_index=token_index,
                padding_mask=padding_mask,
                deterministic=deterministic,
                input_seq_len=input_seq_len,
            )
            # Block returns tuple (x, scores, indices)
            x, cumulative_scores, token_index = result

        return x, cumulative_scores, token_index

    #### unembed ####

    def residual_average(
        self,
        input_size: int,
        residuals: jax.Array,
        cumulative_scores: jax.Array,
        token_index: jax.Array,
    ) -> jax.Array:
        """Average residuals weighted by cumulative scores."""
        scaled_residuals = residuals * jnp.exp(cumulative_scores)[:, :, None]

        summed_residuals = jnp.zeros(
            (residuals.shape[0], input_size, self.n_embd),
            dtype=residuals.dtype,
        )
        B, _ = token_index.shape
        b = jnp.arange(B)[:, None]

        return summed_residuals.at[b, token_index].add(scaled_residuals)

    def unembed(
        self, x: jax.Array, targets: jax.Array | None = None
    ) -> tuple[jax.Array, jax.Array | None]:
        """
        Standard unembed - used when no forking state provided.
        """
        x = self.ln_f(x)
        x = scale_activation(x, ActivationGroup.READOUT)
        logits = x @ self.wte.astype(jnp.bfloat16).T
        return logits, cross_entropy(logits, targets) if targets is not None else None

    def unembed_forked(
        self,
        x: jax.Array,
        cumulative_scores: jax.Array,
        token_index: jax.Array,
        input_seq_len: int,
        targets: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array | None]:
        """
        Compute logits and optional loss after averaging forked residuals.
        """
        if x.shape[1] == input_seq_len:
            # No forking occurred, standard path
            return self.unembed(x, targets)

        # Handle forked tokens with residual averaging
        averaged = self.residual_average(
            input_seq_len, x, cumulative_scores, token_index
        )
        return self.unembed(averaged, targets)

    #### forward ####

    def __call__(
        self,
        idx: jax.Array,
        targets: Optional[jax.Array] = None,
        padding_mask: Optional[jax.Array] = None,
        deterministic: bool = False,
        **kwargs: Any,
    ) -> Tuple[jax.Array, Optional[jax.Array]]:
        """
        Forward pass through Thoughtbubbles.

        Args:
            idx: Input token indices of shape (B, T).
            targets: Target token indices of shape (B, T). Use -1 to ignore.
            padding_mask: Boolean tensor of shape (B, T). True=valid, False=padding.
            deterministic: If False, applies dropout.

        Returns:
            logits: Output logits of shape (B, T, vocab_size).
            loss: Cross-entropy loss if targets provided, else None.
        """
        b, t = idx.shape
        assert t <= self.block_size, (
            f"Cannot forward sequence of length {t}, "
            f"block size is only {self.block_size}"
        )

        # Embed tokens and initialize forking state
        x, cumulative_scores, token_index = self.embed(
            idx, deterministic, padding_mask=padding_mask, **kwargs
        )
        self.sow("plots", "embeddings", x)

        # Process through transformer blocks
        x, cumulative_scores, token_index = self.decode(
            x,
            padding_mask=padding_mask,
            deterministic=deterministic,
            cumulative_scores=cumulative_scores,
            token_index=token_index,
            input_seq_len=t,
            **kwargs,
        )

        return self.unembed_forked(x, cumulative_scores, token_index, t, targets)
