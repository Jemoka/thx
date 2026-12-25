"""Structural visibility. Backends supply absolute query, key and head indices."""

from typing import Any

import jax
import jax.numpy as jnp

from theseus.config import field
from theseus.model.module import Module


class Mask(Module):
    """Allow every query to read every key. Padding applies separately.

    Attributes:
        q_max: Number of queries in this call.
        k_max: Number of keys, including unused cache slots.
        h_max: Total query heads across all devices.
    """

    param_dtype: str = field(
        "architecture/dtype/param", default="float32", kw_only=True
    )
    activation_dtype: str = field(
        "architecture/dtype/activation", default="bfloat16", kw_only=True
    )
    q_max: int | None = None
    k_max: int | None = None
    h_max: int | None = None

    @classmethod
    def components(cls) -> list[type[Any]]:
        """Collect this mask's dependencies.

        Returns:
            An empty list. The default mask has no child modules.
        """
        return []

    @property
    def key_offsets(self) -> tuple[int | None, int | None]:
        """Give the first and last readable keys relative to each query.

        Both ends are inclusive. None leaves that side unrestricted.
        For example, (-2, 0) lets query 5 read keys 3, 4 and 5.
        For a window containing the query, override this property.
        For any other pattern, override __call__ instead.
        """
        return None, None

    def __call__(
        self, i: jax.Array, j: jax.Array, head: jax.Array | None = None
    ) -> jax.Array:
        """Check which queries can read which keys.

        Args:
            i: Zero-based query indices, including cached tokens and padding.
            j: Zero-based key indices, including padding.
            head: Optional zero-based query head indices across all devices.

        Returns:
            Boolean values that broadcast across the supplied indices.
            True lets a query read a key. A scalar True allows every pair.
        """
        first, last = self.key_offsets
        if last is None:
            allowed = jnp.asarray(True)
        else:
            allowed = j <= i if last == 0 else j <= i + last
        if first is not None:
            history = 1 - first  # Include the query's own key.
            allowed = allowed & (j > i - history)
        return allowed
