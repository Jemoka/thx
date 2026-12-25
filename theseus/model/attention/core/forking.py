"""Use fork probabilities in attention scores and values."""

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
from flax.linen import nowrap

from theseus.config import field
from ..projector import Projections
from .base import Core


class ForkingCore(Core):
    """Weight each copy's contribution by the probability of taking its branch."""

    use_fork_channel: bool = field("architecture/use_fork_channel", default=True)

    @nowrap
    def preprocess_qkv(
        self,
        heads: Projections,
        *,
        cumulative_scores: jax.Array | None = None,
        **kwargs: Any,
    ) -> Projections:
        """Weight each token copy by its branch probability.

        Args:
            heads: Projected queries, keys and values for every copy.
            cumulative_scores: Log probabilities shaped [batch, copies].
                The layer masks copies with nonfinite scores.
            **kwargs: Unused layer options.

        Returns:
            Values multiplied by their branch probabilities. With the fork
            channel enabled, the last query and key features add the log
            probability to the dot product before scaling.

        Raises:
            ValueError: Branch probabilities are missing.
        """
        if cumulative_scores is None:
            raise ValueError("ForkingCore requires cumulative_scores")
        # Even a masked key participates in Q @ K.T and its gradient.
        live = jnp.isfinite(cumulative_scores)
        scores = jnp.where(live, cumulative_scores, 0)
        q, k = heads.q, heads.k
        if self.use_fork_channel:
            q = q.at[..., -1].set(1)
            k = k.at[..., -1].set(scores[..., None].astype(k.dtype))
        probabilities = jnp.where(live, jnp.exp(scores), 0)
        values = (heads.v * probabilities[..., None, None]).astype(heads.v.dtype)
        return replace(heads, q=q, k=k, v=values)
