"""Smoothly bound attention logits before softmax."""

from typing import Any

import jax
import jax.numpy as jnp

from theseus.config import field
from .base import Modifier


class Softcap(Modifier):
    """Limit the magnitude of a score while preserving small differences."""

    cap: float = field("architecture/softcap", default=50.0)

    def __post_init__(self) -> None:
        if not 0 < self.cap < float("inf"):
            raise ValueError("The attention softcap must be finite and positive")
        super().__post_init__()

    def __call__(
        self,
        scores: jax.Array,
        i: jax.Array,
        j: jax.Array,
        head: jax.Array,
        modifications: Any = None,
    ) -> jax.Array:
        """Limit each score with a smooth hyperbolic tangent.

        Args:
            scores: Scaled query-key products.
            i: Query indices. Unused.
            j: Key indices. Unused.
            head: Query head indices. Unused.
            modifications: Token data. Unused.

        Returns:
            Scores between -cap and cap.
        """
        return self.cap * jnp.tanh(scores / self.cap)
