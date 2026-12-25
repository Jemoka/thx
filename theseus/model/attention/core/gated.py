"""Output gating for Qwen 3.5 full attention."""

import jax
from flax.linen import nowrap

from ..projector import GatedProjections, Projections
from .base import Core


class GatedCore(Core):
    """Scale each attended feature by a learned factor between zero and one."""

    @nowrap
    def postprocess_attn(self, y: jax.Array, heads: Projections) -> jax.Array:
        """Apply a sigmoid gate before the output projection.

        Args:
            y: Values shaped [batch, queries, heads, features].
            heads: Projections with one gate per output feature.

        Returns:
            Each value multiplied by its gate's sigmoid.

        Raises:
            TypeError: The projector did not supply gate values.
        """
        if not isinstance(heads, GatedProjections):
            raise TypeError("GatedCore requires GatedProjections")
        return y * jax.nn.sigmoid(heads.gate)
