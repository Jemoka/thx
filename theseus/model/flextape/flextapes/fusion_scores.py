"""Compute the log probability of one class without normalizing every output."""

from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from .fusion_gather import MaskedGather


class SelectFirst(MaskedGather):
    r"""Subtract the log normalizer from just the chosen score.

    The usual calculation produces a log probability for every class,
    then reads only the one for class $y$. The model first subtracts the
    largest score $m$ from each score $s_i$ to prevent overflow. It then
    subtracts the same number from every result, the log of the sum of
    the exponentials.

    $$
    m=\max_i s_i,\qquad
    \log p_y=(s_y-m)-\log\sum_i e^{s_i-m}.
    $$

    This FlexTape reads $s_y$ before it subtracts the log of the sum.
    Every score still contributes to the sum, but JAX only needs the
    final subtraction for the requested log probability $\log p_y$.

    References:
        [TRL](https://github.com/huggingface/trl/blob/main/trl/trainer/utils.py#L498-L550)
        implements selective log-softmax. This rule normalizes in float32.
    """

    MASK = False
    RECOMPUTE = False

    @staticmethod
    def _weights(scores: Array, high: Array) -> Array:
        """Subtract the maximum before exponentiating to avoid overflow."""
        return jnp.exp(scores.astype(jnp.float32) - high)

    @staticmethod
    def _maximum(scores: Array) -> Array:
        """Hold each row's maximum fixed when differentiating the log probability."""
        return jax.lax.stop_gradient(scores.astype(jnp.float32).max(-1, keepdims=True))

    @classmethod
    def _totals(cls, scores: Array) -> tuple[Array, Array]:
        """Compute the maximum and the sum of centered exponentials for each row."""
        high = cls._maximum(scores)
        weights = jax.checkpoint(cls._weights) if cls.RECOMPUTE else cls._weights
        return high, weights(scores, high).sum(-1, keepdims=True)

    @classmethod
    def _selected(
        cls, scores: Array, labels: Array, high: Array, total: Array
    ) -> Array:
        """Subtract each row's log normalizer from its selected score."""
        values = scores.astype(jnp.float32)
        chosen = (
            cls._pick(values, labels)
            if cls.MASK
            else jnp.take_along_axis(values, labels[..., None], axis=-1)
        )
        size = scores.shape[-1]
        index = cls._index(labels, size)
        return jnp.where(
            (index >= 0) & (index < size), chosen - high - jnp.log(total), jnp.nan
        )

    @classmethod
    def run(cls, scores: Array, labels: Array) -> Array:
        """Read the chosen score before subtracting the log normalizer.

        Args:
            scores: Scores with classes on the last axis.
            labels: One integer class index per row.

        Returns:
            One log probability per row, retaining the class axis.
        """
        return cls._selected(scores, labels, *cls._totals(scores))


class SelectFirstMasked(SelectFirst):
    r"""Differentiate the selected score using a class mask.

    The model reads one score $s_y$ for the chosen class $y$ and subtracts
    the log of the sum of exponentials. During the backward pass, JAX can
    allocate a row of zeros and write the incoming gradient $g$ at position
    $y$. The remaining term depends on each class probability $p_i$.

    $$
    g\,\frac{\partial\log p_y}{\partial s_i}
    =g\,\mathbf{1}_{i=y}-g\,p_i,\qquad p=\operatorname{softmax}(s).
    $$

    This FlexTape compares each class index $i$ with $y$. It supplies $g$
    where they match and zero elsewhere. JAX can combine the comparison
    with the calculation of the second term, avoiding a separate write
    into a row of zeros.

    References:
        ``fusion_gather.MaskedGather`` supplies the derivative of the early gather.
    """

    MASK = True


class RecomputeSelected(SelectFirstMasked):
    r"""Recompute the exponentials used to normalize the chosen score.

    To find the log probability of class $y$, the model converts the
    scores $s_i$ into float32 weights $w_i$. Subtracting the largest
    score $m$ keeps the exponentials from overflowing. JAX can keep every
    weight in memory until the backward pass.

    $$
    m=\max_i s_i,\qquad w_i=e^{s_i-m},\qquad
    \log p_y=s_y-m-\log\sum_i w_i.
    $$

    This FlexTape tells JAX to keep the inputs to the exponential.
    The backward pass computes $w_i$ again from $s_i$ and $m$, trading
    extra arithmetic for less storage when scores use fewer than 32 bits.
    A comparison with $y$ places the selected score's gradient at the
    correct class.

    References:
        ``jax.checkpoint`` controls which values JAX recomputes.
        ``fusion_gather.MaskedGather`` supplies the gather derivative.
    """

    RECOMPUTE = True


class SaveExponentials(SelectFirst):
    r"""Reuse exponentials when differentiating one log probability.

    Only the log probability of class $y$ receives a gradient $g$ from
    the caller. A general log-softmax backward pass can sum a whole row
    of gradients to find that one value. This FlexTape uses $g$ directly.
    For class score $s_i$, the forward pass computes the exponential $w_i$
    after subtracting the largest score, then sums the weights to get $Z$.

    $$
    w_i=e^{s_i-\max_j s_j},\qquad Z=\sum_i w_i,\qquad
    g\,\frac{\partial\log p_y}{\partial s_i}
    =g\,\mathbf{1}_{i=y}-w_i\frac{g}{Z}.
    $$

    The backward pass subtracts each class's share of $g$ and adds $g$
    back at the chosen class. Saving $w$ and $Z$ avoids computing another
    exponential, at a cost of one float32 weight per class. This rule
    supports reverse-mode differentiation only.

    References:
        ``fusion_gather.MaskedGather.match`` defines the log probability being differentiated.
    """

    REPLAY = False

    @classmethod
    def run(cls, scores: Array, labels: Array) -> Array:
        """Compute the selected log probability and its gradient in reverse mode.

        Args:
            scores: Scores with classes on the last axis.
            labels: One integer class index per row.

        Returns:
            One log probability per row, retaining the class axis.
        """

        @jax.custom_vjp
        def select(x: Array, y: Array) -> Array:
            """Use the same normalization for inference and training."""
            return cls._selected(x, y, *cls._totals(x))

        def forward(x: Array, y: Array) -> tuple[Array, tuple[Array, ...]]:
            """Keep either the original scores or the centered exponentials."""
            if cls.REPLAY:
                high, total = cls._totals(x)
                saved = x
            else:
                high = cls._maximum(x)
                saved = cls._weights(x, high)
                total = saved.sum(-1, keepdims=True)
            return cls._selected(x, y, high, total), (saved, high, total, y)

        def backward(state: tuple[Array, ...], grad: Array) -> tuple[Array, None]:
            """Scale the class probabilities by the incoming derivative."""
            saved, high, total, y = state
            weights = cls._weights(saved, high) if cls.REPLAY else saved
            width = weights.shape[-1]
            index = cls._index(y, width)
            grad = jnp.where((index >= 0) & (index < width), grad, 0)
            positive = jnp.where(index == jnp.arange(width), grad, 0)
            return (positive + weights * (-grad / total)).astype(scores.dtype), None

        select.defvjp(forward, backward)
        value: Array = select(scores, labels)
        return value


class ReplayScores(SaveExponentials):
    r"""Store scores in their input dtype and rebuild the probabilities.

    JAX can save one float32 exponential per class for the backward pass.
    If the original class scores $s_i$ use 16 bits, retaining those scores
    instead halves the storage for that array. This FlexTape also saves
    the largest score $m$ and the sum $Z$ for each token.

    $$
    Z=\sum_j e^{s_j-m},\qquad p_i=\frac{e^{s_i-m}}{Z},\qquad
    \frac{\partial\log p_y}{\partial s_i}=\mathbf{1}_{i=y}-p_i.
    $$

    When the backward pass needs the derivative for the selected class
    $y$, it computes each exponential again and divides by $Z$ to recover
    the class probability $p_i$. This costs one more exponential per class.
    The rule supports reverse-mode differentiation only.

    References:
        ``fusion_scores.SaveExponentials`` implements the same derivative with saved weights.
    """

    REPLAY = True


class WeightedChange(SelectFirst):
    r"""Subtract the probability-weighted change from the chosen change.

    If every score increases by the same amount, the class probabilities
    stay the same. What matters for class $y$ is how its score changes
    relative to the others. For small changes $ds_i$ to scores $s_i$,
    the change in log probability depends on $ds_y$ and the average
    change weighted by the class probabilities $p_i$.

    $$
    p=\operatorname{softmax}(s),\qquad
    d\log p_y=ds_y-\sum_i p_i\,ds_i.
    $$

    This FlexTape computes that one weighted sum and uses a comparison
    with $y$ to pick out $ds_y$. JAX can differentiate the selected result
    in forward mode without forming a derivative for every log probability.
    During the backward pass it recomputes the weights to save memory.

    References:
        ``fusion_gather.MaskedGather.match`` defines the selected log probability.
        ``jax.custom_jvp`` lets JAX transpose this forward derivative.
    """

    @staticmethod
    @jax.checkpoint
    def _weighted(scores: Array, high: Array, change: Array) -> Array:
        """Recompute the weights during the backward pass through this sum."""
        return (SelectFirst._weights(scores, high) * change).sum(-1, keepdims=True)

    @staticmethod
    @jax.custom_jvp
    def run(scores: Array, labels: Array) -> Array:
        """Read one class and use a weighted sum for its derivative.

        Args:
            scores: Scores with classes on the last axis.
            labels: One integer class index per row.

        Returns:
            One log probability per row, retaining the class axis.
        """
        return SelectFirst.run(scores, labels)

    @staticmethod
    def _tangent(primals: Any, tangents: Any) -> tuple[Array, Array]:
        """Subtract the probability-weighted change from the requested change."""
        scores, labels = primals
        change = tangents[0].astype(jnp.float32)
        high, total = SelectFirst._totals(scores)
        size = scores.shape[-1]
        index = MaskedGather._index(labels, size)
        chosen = jnp.where(index == jnp.arange(size), change, 0).sum(-1, keepdims=True)
        delta = chosen - WeightedChange._weighted(scores, high, change) / total
        return SelectFirst._selected(scores, labels, high, total), jnp.where(
            (index >= 0) & (index < size), delta, 0
        )


WeightedChange.run.defjvp(WeightedChange._tangent)


class GlobalMaximum(SelectFirst):
    r"""Split the vocabulary sum into independent groups of classes.

    Computing the log probability of class $y$ requires adding contributions
    from the whole vocabulary. This FlexTape divides the scores $s_i$ into
    blocks $B$ of 1,024 classes when the vocabulary size is a multiple
    of 1,024. Otherwise it uses one block.

    $$
    m=\max_i s_i,\qquad Z_B=\sum_{i\in B}e^{s_i-m},\qquad
    \log p_y=s_y-m-\log\sum_B Z_B.
    $$

    All blocks subtract the same largest score $m$ to keep their
    exponentials finite. Once $m$ is known, JAX can compute each block's
    sum $Z_B$ independently and then add those sums. Changing the order
    of addition can change rounding.

    References:
        [Cut Your Losses](https://arxiv.org/abs/2411.09009) separates the
        target score from the vocabulary reduction. This rule starts from
        scores the model has already projected.
    """

    LOCAL = False

    @staticmethod
    def _blocks(scores: Array) -> Array:
        """Expose whole groups of 1,024 classes when the vocabulary divides evenly."""
        width = scores.shape[-1]
        block = 1024 if width % 1024 == 0 else width
        return scores.reshape(*scores.shape[:-1], width // block, block)

    @classmethod
    def _totals(cls, scores: Array) -> tuple[Array, Array]:
        """Combine block sums after giving them all the same reference maximum."""
        blocks = cls._blocks(scores)
        local = cls._maximum(blocks)
        high = local.max(-2)
        offset = (
            jnp.where(jnp.isneginf(local), 0, local) if cls.LOCAL else high[..., None]
        )
        parts = cls._weights(blocks, offset).sum(-1, keepdims=True)
        if cls.LOCAL:
            parts *= jnp.exp(local - high[..., None])
        return high, parts.sum(-2)


class LocalMaximum(GlobalMaximum):
    r"""Normalize each vocabulary block as soon as its maximum is known.

    When all blocks of class scores share one maximum, each block must
    wait for the largest score in the entire vocabulary. This FlexTape
    lets each block $B$ subtract its own maximum $m_B$ from its scores
    $s_i$ and sum the exponentials to get $Z_B$.

    $$
    m_B=\max_{i\in B}s_i,\qquad Z_B=\sum_{i\in B}e^{s_i-m_B},
    \qquad m=\max_B m_B,\qquad Z=\sum_B e^{m_B-m}Z_B.
    $$

    Those sums use different scales. Once the overall maximum $m$ is
    known, the rule rescales each sum before adding it to the total $Z$.
    A block containing only negative infinities contributes zero when
    another block has a finite score. The extra scaling can change rounding.

    References:
        [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)
        gives the rule for combining sums centered on different maxima.
    """

    LOCAL = True


class ReplayLocal(ReplayScores):
    r"""Combine local sums, then use the global sum in the reverse pass.

    Each block $B$ subtracts its own largest score $m_B$ before summing
    the exponentials to get $Z_B$. JAX could keep the intermediate
    values for every block to differentiate those steps. This FlexTape
    saves each score $s_i$ and two numbers for the whole row, the
    largest score $m$ and the combined sum $Z$. Together they give
    the derivative of the log probability of the chosen class $y$.

    $$
    Z=\sum_B e^{m_B-m} Z_B,\qquad
    \frac{\partial\log p_y}{\partial s_i}
    =\mathbf{1}_{i=y}-\frac{e^{s_i-m}}{Z}.
    $$

    The backward pass computes each class probability directly from the
    saved scores and the two numbers shared by the row. It repeats the
    exponentials but skips differentiating every block's rescaling. This
    can round differently from differentiating the original calculation.

    References:
        ``fusion_scores.LocalMaximum`` computes the block sums.
        ``fusion_scores.ReplayScores`` reconstructs the probabilities.
    """

    _totals = staticmethod(LocalMaximum._totals)


class OnlineScores(ReplayScores):
    r"""Update a running maximum and exponential sum one block at a time.

    A sum over the vocabulary can leave a separate result for each block
    of classes. This FlexTape combines each new block with the running
    total immediately. For the classes already processed, $a$ is the
    largest score and $A$ is the sum of exponentials after subtracting
    $a$. The next block has its own maximum $b$ and sum $B$.

    $$
    m=\max(a,b),\qquad Z=A\,e^{a-m}+B\,e^{b-m}.
    $$

    The two sums need the same scale before JAX can add them. The rule
    rescales both using the larger maximum $m$, then passes only $m$ and
    the updated sum $Z$ to the next block. Fully masked blocks contribute
    zero. Processing blocks in order limits temporary storage, but each
    block must wait for the previous one. The backward pass rebuilds
    probabilities from the scores and the final values of $m$ and $Z$.

    References:
        [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)
        describes this running maximum and rescaling of the partial sum.
    """

    @classmethod
    def _totals(cls, scores: Array) -> tuple[Array, Array]:
        """Accumulate stable block sums while keeping only two values per token."""

        def step(
            state: tuple[Array, Array], block: Array
        ) -> tuple[tuple[Array, Array], None]:
            """Rescale both contributions when the running maximum changes."""
            previous, total = state
            local = cls._maximum(block)
            high = jnp.maximum(previous, local)
            safe = jnp.where(jnp.isneginf(high), 0, high)
            mass = cls._weights(block, jnp.where(jnp.isneginf(local), 0, local)).sum(
                -1, keepdims=True
            )
            updated = total * jnp.exp(previous - safe) + mass * jnp.exp(local - safe)
            return (high, updated), None

        zeros = jnp.zeros((*scores.shape[:-1], 1), jnp.float32)
        initial = (jnp.full_like(zeros, -jnp.inf), zeros)
        result: tuple[Array, Array] = jax.lax.scan(
            step, initial, jnp.moveaxis(GlobalMaximum._blocks(scores), -2, 0)
        )[0]
        return result
