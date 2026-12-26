"""Losses for language models."""

import jax
import jax.numpy as jnp


def cross_entropy(logits: jax.Array, targets: jax.Array) -> jax.Array:
    """Average the negative log probability of the correct tokens.

    Args:
        logits: One score per vocabulary entry for each token.
        targets: One vocabulary index per token. Use -1 to ignore a token.

    Returns:
        The mean loss in float32, or zero if every token is ignored.

    Raises:
        ValueError: The number or arrangement of targets differs from the tokens.
    """
    if targets.shape != logits.shape[:-1]:
        raise ValueError("Expected one target per token")
    valid = targets != -1
    logp = jax.nn.log_softmax(logits.astype(jnp.float32))
    selected = jnp.take_along_axis(logp, targets[..., None], axis=-1)[..., 0]
    return -jnp.where(valid, selected, 0.0).sum() / jnp.maximum(1, valid.sum())
