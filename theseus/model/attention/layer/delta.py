"""Qwen 3.5 linear attention carries two fixed-size arrays between calls.

    tokens  ->  projector.input  ->  delta core  ->  projector.output
                       |                  |
                  conv_state          gd_state
                       |                  |
                       +---- payload -----+

The convolution needs the previous input channels. The delta rule needs
one key-to-value matrix per head. Both are replaced after each call.
"""

from typing import Any, cast

import flax.linen as nn
import jax
import jax.numpy as jnp

from ..base import Attention
from ..core import GatedDeltaCore
from ..mask import Causal
from ..projector import GatedDeltaProjector, Projections


class GatedDeltaNet(Attention):
    """Run causal delta attention without retaining a sequence of keys or values."""

    PROJECTOR = GatedDeltaProjector
    CORE = GatedDeltaCore
    MASK = Causal

    def setup(self) -> None:
        """Keep the core's RMSNorm at the original Qwen checkpoint path."""
        super().setup()
        nn.share_scope(self, self.core)

    def flops(self, seq: int) -> float:
        """Count training operations for a sequence.

        Args:
            seq: Number of tokens.

        Returns:
            Projection costs plus two matrix reads and one update per token.
        """
        projector = cast(GatedDeltaProjector, self.projector)
        matrix_size = projector.n_head * projector.key_dim * projector.value_dim
        return projector.flops(seq) + 6 * seq * 3 * matrix_size

    def compute_inputs(
        self,
        x: jax.Array,
        padding_mask: jax.Array | None,
        *,
        positions: jax.Array | None,
        cache_max_len: int | None,
        payload: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[Projections, jax.Array | None, jax.Array | None, dict[str, Any] | None]:
        """Read the convolution history and zero left padding.

        Args:
            x: Incoming vectors shaped [batch, tokens, features].
            padding_mask: Flags shaped [batch, tokens]. False marks padding.
            positions: Unused. Delta attention has no rotary positions.
            cache_max_len: Unused. The state has fixed size.
            payload: Must be None. The layer reads its own recurrent state.
            **kwargs: Extra projector inputs.

        Returns:
            Projected heads, padding flags, no slot offset and previous state.

        Raises:
            ValueError: A score modifier or token payload was supplied.
        """
        if self.MODIFIER is not None or payload is not None:
            raise ValueError("Delta attention has no softmax scores to modify")
        if self.SUPPORTS_KV_CACHE and self.is_mutable_collection("cache"):
            _, _, _, payload = self.update_kv_cache()
        if padding_mask is not None:
            x = jnp.where(padding_mask[..., None], x, 0)
        projector = cast(GatedDeltaProjector, self.projector)
        history = None if payload is None else payload["conv_state"]
        heads = projector.input(x, positions, conv_state=history, **kwargs)
        return self._cast_attention_heads(heads), padding_mask, None, payload

    def compute_outputs(
        self,
        y: jax.Array,
        padding_mask: jax.Array | None,
        *,
        deterministic: bool,
    ) -> jax.Array:
        """Merge the gated heads without attention dropout.

        Args:
            y: Gated values shaped [batch, tokens, heads, value width].
            padding_mask: Already applied before the input projection.
            deterministic: Unused because this layer omits dropout.

        Returns:
            Token vectors shaped [batch, tokens, features].
        """
        return self.projector.output(y)
