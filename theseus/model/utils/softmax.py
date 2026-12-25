"""Online softmax for attention and vocabulary tiles."""

import math

import jax
import jax.numpy as jnp


def update(
    scores: jax.Array,
    keep: jax.Array | None,
    maximum: jax.Array,
    total: jax.Array,
    width: int = 1,
    *,
    max_log2_weight: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Add one column tile to the running softmax.

    Args:
        scores: Scores for a tile of columns in each row.
        keep: Boolean table. True permits a pair. None permits every pair.
        maximum: Previous shift per row, in base-two units.
        total: Previous sum of weights per row.
        width: Divide scores by its square root. Use one for logits.
        max_log2_weight: Keep the shift until a weight would exceed
            2**max_log2_weight. Zero tracks the maximum every tile.

    Returns:
        Updated shifts and totals, the multiplier for the previous
        output and weights for the current values. Empty rows stay zero.
    """
    factor = math.log2(math.e) / math.sqrt(width)
    if max_log2_weight:
        # Keep the numerator in tensor memory until a row needs rescaling.
        if keep is not None:
            scores = jnp.where(keep, scores, -jnp.inf)
        new_max = jnp.maximum(maximum, jnp.max(scores, axis=1) * factor)
        new_max = jnp.where(new_max > maximum + max_log2_weight, new_max, maximum)
    else:
        logits = scores * factor
        if keep is not None:
            logits = jnp.where(keep, logits, -jnp.inf)
        new_max = jnp.maximum(maximum, jnp.max(logits, axis=1))
    # An empty row has no maximum yet. Keep its total and output at zero.
    shift = (
        jnp.where(new_max == -jnp.inf, 0.0, new_max) if keep is not None else new_max
    )
    if max_log2_weight:
        scale = jnp.where(new_max == -jnp.inf, 1.0, jnp.exp2(maximum - shift))
        logits = scores * factor
    else:
        scale = jnp.exp2(maximum - shift)
    weights = jnp.exp2(logits - jax.lax.broadcast_in_dim(shift, scores.shape, (0,)))
    return new_max, total * scale + jnp.sum(weights, axis=1), scale, weights


def probabilities(
    logits: jax.Array, normalizer: jax.Array, visible: jax.Array | None
) -> jax.Array:
    """Recover probabilities without recomputing the whole softmax.

    Args:
        logits: Scaled scores in base-two units.
        normalizer: Base-two log of each row's sum of exponentials.
        visible: Boolean table. False hides a pair. None allows all pairs.

    Returns:
        Probabilities with zeros for hidden pairs.
    """
    log_weights = logits - normalizer
    if visible is not None:
        log_weights = jnp.where(visible, log_weights, -jnp.inf)
    return jnp.exp2(log_weights)
