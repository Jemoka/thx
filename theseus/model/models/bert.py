"""Masked diffusion language model."""

from typing import Any

import jax
import jax.numpy as jnp

from theseus.model.models.base import GPT


class Bert(GPT):
    """GPT scored with the masked diffusion objective.

    The caller corrupts the input: it masks each token with probability t and
    passes targets holding the clean token at masked positions and -1 elsewhere.
    """

    def loss(
        self,
        logits: jax.Array,
        targets: jax.Array,
        t: jax.Array | float = 1.0,
        padding_mask: jax.Array | None = None,
    ) -> jax.Array:
        """1/t-weighted cross-entropy on masked positions, averaged over real tokens.

        A sequence masks about a fraction t of its tokens, so 1/t scales the sum
        over masked positions back to a per-token average; that is why the
        denominator counts every real token and not only the masked ones. With
        the default t = 1 and every position a target, this is GPT's loss.

        Args:
            t: Noise level per sequence, of shape (B, 1).
            padding_mask: True for real tokens. None counts every position.
        """
        is_masked = targets != -1
        log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
        nll = -jnp.take_along_axis(
            log_probs, jnp.where(is_masked, targets, 0)[..., None], axis=-1
        )[..., 0]
        weighted = jnp.where(is_masked, nll / t, 0.0)
        n_tokens = jnp.maximum(
            targets.size if padding_mask is None else padding_mask.sum(), 1
        )
        return weighted.sum() / n_tokens

    def __call__(
        self,
        idx: jax.Array,
        targets: jax.Array | None = None,
        padding_mask: jax.Array | None = None,
        deterministic: bool = False,
        t: jax.Array | float = 1.0,
        **kwargs: Any,
    ) -> tuple[jax.Array, jax.Array | None]:
        logits, _ = super().__call__(
            idx, padding_mask=padding_mask, deterministic=deterministic, **kwargs
        )
        if targets is None:
            return logits, None
        return logits, self.loss(logits, targets, t, padding_mask)
