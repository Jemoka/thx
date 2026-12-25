"""Attention with Linear Biases (ALiBi)."""

from typing import Any

import jax
import jax.numpy as jnp

from theseus.config import field
from .base import Modifier


class ALiBi(Modifier):
    """Penalize distant keys at a different rate on each head."""

    n_head: int = field("architecture/n_head", kw_only=True)

    def __call__(
        self,
        scores: jax.Array,
        i: jax.Array,
        j: jax.Array,
        head: jax.Array,
        modifications: Any = None,
    ) -> jax.Array:
        """Penalize distant keys at a different rate per head.

        Args:
            scores: Scaled query-key products.
            i: Query indices, starting at zero and counting padding.
            j: Key indices, starting at zero and counting padding.
            head: Global query head indices, starting at zero.
            modifications: Unused. ALiBi derives its bias from positions.

        Returns:
            Scores minus each head's slope times the token distance.

        Raises:
            ValueError: The configured number of query heads is nonpositive.
        """
        if self.n_head <= 0:
            raise ValueError("ALiBi needs a positive number of query heads")
        count = 1 << (self.n_head.bit_length() - 1)
        rank = jnp.where(head < count, head + 1.0, head - count + 0.5)
        slope = jnp.exp2((-8.0 / count) * rank)
        return scores - slope * jnp.abs(i - j)
