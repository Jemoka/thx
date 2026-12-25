"""Causal attention over the expanded sequence of forked tokens."""

from typing import Any, ClassVar

import jax
import jax.numpy as jnp

from ..core import ForkingCore
from ..projector import Projector, RotaryProjector
from .base import SelfAttention


class RotaryForkingAttention(SelfAttention):
    """Attend in fork order. A new fork can change earlier rotary positions."""

    PROJECTOR: ClassVar[type[Projector]] = RotaryProjector
    CORE = ForkingCore
    SUPPORTS_KV_CACHE = False

    def __call__(
        self,
        x: jax.Array,
        deterministic: bool = False,
        cache_max_len: int | None = None,
        *,
        padding_mask: jax.Array | None = None,
        token_index: jax.Array | None = None,
        cumulative_scores: jax.Array | None = None,
        **kwargs: Any,
    ) -> jax.Array:
        """Attend to token copies in fork order.

            original tokens    PAD  A  B
            expanded tokens    PAD  A  A  B
            token_index          0  1  1  2
            expanded padding     0  1  1  1

        With rotary encoding, copies share one position step.
        For [0, 0, 1, 2] the positions are [0.5, 1, 2, 3].

        Args:
            x: Vectors shaped [batch, copies, features].
            deterministic: Set True to disable dropout.
            cache_max_len: Unused. Forks can change earlier positions.
            padding_mask: [batch, original tokens] flags. True marks real tokens.
                Numeric zeros mean False. Other numbers mean True.
            token_index: Zero-based original token for each copy.
            cumulative_scores: Log probabilities shaped [batch, copies].
                A nonfinite score marks a discarded copy.
            **kwargs: Additional arguments for the attention layer.

        Returns:
            One vector for each copy, in the same order.

        Raises:
            ValueError: A copy lacks a token index or log probability.
        """
        if token_index is None or cumulative_scores is None:
            raise ValueError("Each fork needs token_index and cumulative_scores")
        if token_index.shape != x.shape[:2] or cumulative_scores.shape != x.shape[:2]:
            raise ValueError("Each fork must have one token index and one log score")
        kwargs["positions"], padding_mask = self.fork_positions_and_padding(
            token_index, padding_mask, cumulative_scores
        )
        return super().__call__(
            x,
            padding_mask=padding_mask,
            deterministic=deterministic,
            cumulative_scores=cumulative_scores,
            **kwargs,
        )

    def fork_positions_and_padding(
        self,
        token_index: jax.Array,
        padding_mask: jax.Array | None,
        cumulative_scores: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Assign positions and padding flags to token copies.

        Args:
            token_index: Original token for each copy, shaped [batch, copies].
            padding_mask: Optional [batch, tokens] flags. True means a real token.
            cumulative_scores: Log probabilities shaped [batch, copies].

        Returns:
            Positions and flags shaped [batch, copies]. True keeps a copy
            whose original token is real and whose score is finite.
            Rotary positions divide one step among copies of the same token.
        """
        live = jnp.isfinite(cumulative_scores)
        if padding_mask is not None:
            live &= jnp.take_along_axis(
                padding_mask.astype(jnp.bool_), token_index, axis=1
            )
        positions = token_index
        if isinstance(self.projector, RotaryProjector):
            counts = jnp.zeros((token_index.shape[0], self.block_size), dtype=jnp.int32)
            batch = jnp.arange(token_index.shape[0])[:, None]
            counts = counts.at[batch, token_index].add(1)
            positions = jnp.cumsum(1.0 / counts[batch, token_index], axis=1)
        return positions, live


class ForkingAttention(RotaryForkingAttention):
    """Attend to fork copies without rotating their queries or keys.

    Learned positions, if enabled, are added before the tokens fork.
    """

    PROJECTOR = Projector
