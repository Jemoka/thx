"""Rotate packed GPT query and key heads before caching."""

from dataclasses import replace
from typing import Any

import jax

from theseus.config import field
from theseus.model.layers.rope import RotaryPosEncoding
from .base import Projector, Projections


class RotaryProjector(Projector):
    """Packed GPT heads with rotary position encoding."""

    rope_theta: float = field("architecture/pos_embed/rope_theta", default=10000.0)

    def setup(self) -> None:
        """Use the full head for rotation."""
        super().setup()
        self.rope = RotaryPosEncoding(self.head_dim, base=self.rope_theta)

    def input(self, x: jax.Array, positions: jax.Array, **kwargs: Any) -> Projections:
        """Rotate the new queries and keys before caching.

        Args:
            x: Vectors shaped [batch, tokens, features].
            positions: Rotary positions shaped [tokens] or [batch, tokens].
            **kwargs: Extra inputs supplied by the layer.

        Returns:
            Rotated queries and keys, plus the unrotated values.
        """
        heads = super().input(x, positions, **kwargs)
        q, k = self.rope(heads.q, heads.k, t=positions)
        return replace(heads, q=q, k=k)
