import jax
import flax.linen as nn
import jax.numpy as jnp

from typing import Optional, Tuple, List, Sequence, Any, Type

from theseus.model.block import Block, RoPEBlock
from theseus.model.layers import LayerNorm
from theseus.model.axes import Axes
from theseus.model.module import Module
from theseus.model.parameterization import (
    ActivationGroup,
    ParameterGroup,
    parameterization,
    scale_activation,
)
from theseus.model.loss import cross_entropy

from theseus.base.axis import ShardingPlan
from theseus.config import field, configure
from theseus.base.axis import Axis


class GPT(Module):
    n_layers: int = field("architecture/n_layers", default=32)
    n_embd: int = field("architecture/n_embd", default=2048)
    pos_embed: str = field("architecture/pos_embed/type", default="rope")
    sinusoidal_base: float = field(
        "architecture/pos_embed/sinusoidal_base", default=10000.0
    )
    block_size: int = field("architecture/block_size", default=512)
    dropout: float = field("architecture/dropout", default=0.0)
    vocab_size: int = field("architecture/vocab_size", default=100288)
    instrument_residual: bool = field(
        "architecture/instrumentation/residual", default=False
    )

    #### setup ####

    @classmethod
    def components(cls) -> List[Type[Any]]:
        return [Block, RoPEBlock, LayerNorm]

    def setup(self) -> None:
        assert self.vocab_size is not None
        assert self.block_size is not None

        # Token embedding table
        self.wte: jax.Array = self.param(
            "wte",
            parameterization(
                nn.initializers.normal(0.02),
                axes=(Axes.VOCAB.value, Axes.N_EMBD.value),
                group=ParameterGroup.TOKEN_EMBEDDING,
            ),
            (self.vocab_size, self.n_embd),
            self._param_dtype,
        )

        self.setup_positions()

        self.drop = nn.Dropout(rate=self.dropout)
        self.blocks = self.setup_blocks()
        self.setup_final_norm()

    def setup_blocks(self) -> Sequence[Module]:
        """Return the stack in execution order, one block per layer by default.

        Flax uses the list indices for checkpoint paths such as blocks_0/attn.
        Declare additional block types in components() for configuration discovery.
        """
        block = RoPEBlock if self.pos_embed == "rope" else Block
        return [configure(block) for _ in range(self.n_layers)]

    def setup_final_norm(self) -> None:
        """Create the normalization applied before the output projection."""
        self.ln_f = configure(LayerNorm)

    def setup_positions(self) -> None:
        """Allocate only learned positions; fixed encodings have no state."""
        if self.pos_embed not in ("rope", "learned", "sinusoidal", "nope"):
            raise ValueError(f"Unknown architecture/pos_embed/type: {self.pos_embed}")
        if self.pos_embed == "sinusoidal" and self.sinusoidal_base <= 1:
            raise ValueError("sinusoidal_base must be greater than one")
        if self.pos_embed == "learned":
            self.wpe: jax.Array = self.param(
                "wpe",
                parameterization(
                    nn.initializers.normal(0.02),
                    axes=(Axes.BLOCK_SIZE.value, Axes.N_EMBD.value),
                    group=ParameterGroup.POSITION_EMBEDDING,
                ),
                (self.block_size, self.n_embd),
                self._param_dtype,
            )

    #### project ####

    def positions(
        self,
        x: jax.Array,
        *,
        padding_mask: Optional[jax.Array] = None,
        positions: Optional[jax.Array] = None,
        **kwargs: Any,
    ) -> jax.Array:
        """Add learned or sinusoidal embeddings before the first block.

        Positions are zero-based indices shaped [tokens] or [batch, tokens].
        Without explicit positions, the first real token in this call starts
        at zero. Pass continuing positions when decoding with a cache.
        """
        if self.pos_embed in ("rope", "nope"):
            return x
        if positions is None:
            positions = jnp.arange(x.shape[-2])
            if padding_mask is not None:
                counts = jnp.cumsum(
                    padding_mask.astype(jnp.bool_), axis=-1, dtype=jnp.int32
                )
                positions = jnp.maximum(counts - 1, 0)
        if self.pos_embed == "sinusoidal":
            # Adjacent sine/cosine channels share base ** (2i / width).
            channels = jnp.arange(self.n_embd)
            angles = positions[..., None].astype(jnp.float32) / jnp.power(
                self.sinusoidal_base, (2 * (channels // 2)) / self.n_embd
            )
            encoding = jnp.where(channels % 2 == 0, jnp.sin(angles), jnp.cos(angles))
            # Match the 0.02 RMS of GPT's initialized learned position vectors.
            encoding = encoding * (0.02 * 2**0.5)
        else:
            encoding = jnp.take(self.wpe, positions, axis=0)
        return x + encoding.astype(x.dtype)

    def embed(
        self,
        idx: jax.Array,
        deterministic: bool = False,
        *,
        padding_mask: Optional[jax.Array] = None,
        **kwargs: Any,
    ) -> Any:
        """Compute token and positional embeddings given inputs."""

        # Token embeddings
        x = jnp.take(self.wte, idx, axis=0).astype(self._activation_dtype)

        x = self.positions(x, padding_mask=padding_mask, **kwargs)

        x = self.drop(x, deterministic=deterministic)

        return x

    def unembed(
        self, x: jax.Array, targets: jax.Array | None = None
    ) -> tuple[jax.Array, jax.Array | None]:
        """Return vocabulary logits and optional mean cross-entropy."""
        # Scaling the shared weights would also change the input embeddings.
        x = scale_activation(self.ln_f(x), ActivationGroup.READOUT)

        # owo, what's this? A "high-performance library" doing naive unembedding!?
        #
        # Meet your first FlexTape. You write ordinary JAX, and theseus looks
        # for expressions it knows how to speed up when it traces the forward
        # pass.
        #
        # Here, you just write `cross_entropy(x @ w.T, targets)`. When the
        # rule matches, theseus replaces the projection and loss together
        # with the tiled implementation in `theseus/model/unembed.py`.
        #
        # To see how this works, look at
        # `theseus/model/flextape/flextapes/unembed.py`.
        logits = x @ self.wte.astype(self._activation_dtype).T
        return logits, cross_entropy(logits, targets) if targets is not None else None

    #### decode ####

    def decode(
        self,
        x: jax.Array,
        padding_mask: Optional[jax.Array] = None,
        deterministic: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Compute decoded residual channels given embeddings."""

        for layer, block in enumerate(self.blocks):
            residual = x
            x = block(
                x, padding_mask=padding_mask, deterministic=deterministic, **kwargs
            )
            self.measure(x, residual, layer, padding_mask)
        return x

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
        Args:
            idx: Input token indices of shape (B, T).
            targets: Target token indices of shape (B, T). Use -1 to ignore positions.
            padding_mask: Boolean tensor of shape (B, T). True for valid tokens,
                False for padding tokens.
            deterministic: If False, applies dropout.
            **kwargs: Forwarded to embeddings and blocks. Pass positions
                shaped [tokens] or [batch, tokens] for cached continuation.

        Returns:
            logits: Output logits of shape (B, T, vocab_size).
            loss: Cross-entropy loss if targets provided, else None.
        """
        b, t = idx.shape
        assert t <= self.block_size, (
            f"Cannot forward sequence of length {t}, block size is only {self.block_size}"
        )

        # get embeddings
        x = self.embed(idx, deterministic, padding_mask=padding_mask, **kwargs)

        # Transformer blocks
        x = self.decode(
            x, padding_mask=padding_mask, deterministic=deterministic, **kwargs
        )

        return self.unembed(x, targets)

    #### instrumentation ####

    def measure(
        self,
        x: jax.Array,
        residual: jax.Array,
        depth: int,
        padding_mask: Optional[jax.Array],
    ) -> None:
        """Measure the residual update after one effective layer."""

        ####### residual diagnostics #######

        if not self.instrument_residual:
            return

        update = x - residual
        residual_f32 = residual.astype(jnp.float32)
        update_f32 = update.astype(jnp.float32)
        residual_rms = jnp.sqrt(jnp.mean(residual_f32**2, axis=-1))
        update_rms = jnp.sqrt(jnp.mean(update_f32**2, axis=-1))
        update_residual_cosine = jnp.mean(
            residual_f32 * update_f32, axis=-1
        ) / jnp.maximum(residual_rms * update_rms, 1e-8)
        if padding_mask is None:
            scalar_mask = jnp.ones_like(residual_rms)
        else:
            scalar_mask = padding_mask.astype(residual_rms.dtype)
        scalar_count = jnp.maximum(jnp.sum(scalar_mask), 1)

        self.sow(
            "scalars",
            f"depth/{depth}/update_to_residual_norm",
            jnp.sum(update_rms / jnp.maximum(residual_rms, 1e-8) * scalar_mask)
            / scalar_count,
        )
        self.sow(
            "scalars",
            f"depth/{depth}/update_rms_norm",
            jnp.sum(update_rms * scalar_mask) / scalar_count,
        )
        self.sow(
            "scalars",
            f"depth/{depth}/residual_rms_norm",
            jnp.sum(residual_rms * scalar_mask) / scalar_count,
        )
        self.sow(
            "scalars",
            f"depth/{depth}/update_residual_cosine",
            jnp.sum(update_residual_cosine * scalar_mask) / scalar_count,
        )

        ####### end residual diagnostics #######

    def flops(self, seq: int) -> float:
        return float(
            sum(block.flops(seq) for block in self.blocks)
            + 6 * seq * self.n_embd * self.vocab_size
        )

    #### sharding ####

    @property
    def sharding(self) -> ShardingPlan:
        return ShardingPlan(
            ep=[(Axes.N_EXPERT.value, Axis.EXPERT)],
            tp=[
                (Axes.VOCAB.value, None),
                (Axes.BLOCK_SIZE.value, None),
                (Axes.N_EMBD.value, None),
                (Axes.N_EMBD_FF.value, Axis.SHARD),
                (Axes.N_EMBD_OUT.value, Axis.SHARD),
                (Axes.N_ATTN.value, Axis.SHARD),
            ],
            zero=[
                (Axes.VOCAB.value, Axis.DATA),
                (Axes.BLOCK_SIZE.value, Axis.DATA),
                (Axes.N_EMBD_FF.value, Axis.DATA),
                (Axes.N_EMBD_OUT.value, Axis.DATA),
                (Axes.N_ATTN.value, Axis.DATA),
            ],
        )
