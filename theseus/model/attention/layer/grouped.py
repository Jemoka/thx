"""Grouped attention for the contrib decoder families."""

from typing import Any
import jax

from theseus.config import configure, field
from ..base import Attention
from ..core import Core, GatedCore
from ..mask import Causal, CausalWindow, Mask
from ..projector import GatedGroupedProjector, GroupedProjector


class GroupedSelfAttention(Attention):
    """Grouped queries with optional sliding windows."""

    PROJECTOR = GroupedProjector
    MASK = Causal
    CORE = Core

    use_sliding_window: bool = field("architecture/use_sliding_window", default=False)
    sliding_window: int = field("architecture/sliding_window", default=-1)

    def build_mask(self, q: jax.Array, k: jax.Array, **kwargs: Any) -> Mask:
        """Choose a sliding window or the layer's usual mask.

        Args:
            q: Query heads shaped [batch, queries, heads, features].
            k: Key heads shaped [batch, keys, heads, features].
            **kwargs: Pass sliding=True to use the configured window.

        Returns:
            A positive window includes the current token. With sliding
            disabled, return the layer's causal or bidirectional mask.

        Raises:
            ValueError: A bidirectional layer requests a causal window.
        """
        if kwargs.get("sliding", self.use_sliding_window) and self.sliding_window > 0:
            if self.bidirectional:
                raise ValueError("Bidirectional sliding windows are unsupported")
            mask: Mask = configure(
                CausalWindow,
                q_max=q.shape[1],
                k_max=k.shape[1],
                h_max=q.shape[2],
                window=self.sliding_window,
                parent=None,
            )
            return mask
        return super().build_mask(q, k, **kwargs)


class Qwen35Attention(GroupedSelfAttention):
    """Qwen 3.5 full attention with normalized queries and keys and gated outputs."""

    PROJECTOR = GatedGroupedProjector
    CORE = GatedCore
