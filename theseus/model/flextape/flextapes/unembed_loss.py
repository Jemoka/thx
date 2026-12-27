"""Share cross-entropy statistics across the loss and its derivative.

For a labeled row with scores z and target t, the loss is
log(sum(exp(z))) - z[t]. Subtracting the same constant from every score
leaves the loss unchanged. Different shifts or reductions can change
rounding. The rules that save intermediate results require reverse mode.
"""

from __future__ import annotations

from functools import partial
from typing import ClassVar
import jax
import jax.numpy as jnp

from theseus.model.loss import cross_entropy
from ..base import FlexTape

A = jax.Array


class TargetRelativeLoss(FlexTape):
    r"""Subtract the selected score before computing the log denominator.

    Cross-entropy needs the log probability of just one class, the target
    $t$. The usual expression computes log probabilities for every class and
    then selects one. This rule first subtracts the target score $z_t$ from
    every score $z_i$.

    $$
    \ell=\log\sum_i e^{z_i}-z_t
    =\log\sum_i e^{z_i-z_t}.
    $$

    The logarithm of the sum now gives the loss directly. JAX still
    subtracts the largest shifted score before taking exponentials to
    prevent overflow. Subtracting the target first can change rounding when
    scores are far apart.

    References:
        theseus.model.loss.cross_entropy selects the target after log-softmax.
        [Cut Your Losses](https://arxiv.org/abs/2411.09009) also separates
        the target score from normalization. Here the scores already exist.
    """

    center: ClassVar[bool] = False
    blocks: ClassVar[bool] = False
    penalty: ClassVar[float] = 0.0
    save: ClassVar[str] = ""

    @staticmethod
    def _mean(losses: A, labels: A) -> A:
        """Count labeled tokens only, returning zero for an entirely ignored batch."""
        valid = labels != -1
        return jnp.where(valid, losses, 0.0).sum() / jnp.maximum(1, valid.sum())

    @staticmethod
    def match(scores: A, labels: A) -> A:
        """Find the model's ordinary integer-label cross-entropy.

        Args:
            scores: Unnormalized scores with classes on the last axis.
            labels: The target class for each row, or -1 to skip it.

        Returns:
            The average loss over labeled rows.
        """
        return cross_entropy(scores, labels)

    @classmethod
    def run(cls, scores: A, labels: A) -> A:
        """Combine the target score with the log denominator for each row.

        Args:
            scores: One score per class.
            labels: Each row's target index, or -1 for an ignored row.

        Returns:
            Mean cross-entropy, including the penalty if the pattern has one.
        """
        if cls.save:
            return cls._cached(scores, labels, cls)
        return cls._statistics(scores, labels)[0]

    @classmethod
    def _statistics(cls, raw: A, labels: A) -> tuple[A, A, A | None, A | None]:
        """Compute the mean loss and the quantities needed to reconstruct probabilities."""
        scores = raw.astype(jnp.float32)
        index = jnp.where(labels == -1, 0, labels)[..., None]
        selected = jnp.take_along_axis(scores, index, -1)[..., 0]
        peak = jax.lax.stop_gradient(scores.max(-1) if cls.center else selected)
        shifted = scores - peak[..., None]
        numer: A | None = None
        total: A | None = None
        if cls.center:
            numer = jnp.exp(shifted)
            total = numer.sum(-1)
            log_total = jnp.log(total)
        else:
            if cls.blocks:
                pad = -scores.shape[-1] % 256
                blocks = jnp.pad(
                    shifted,
                    [(0, 0)] * labels.ndim + [(0, pad)],
                    constant_values=-jnp.inf,
                )
                shifted = jax.nn.logsumexp(
                    blocks.reshape(*labels.shape, -1, 256), axis=-1
                )
            log_total = jax.nn.logsumexp(shifted, axis=-1)
        loss = log_total - (selected - peak)
        if cls.penalty:
            loss = loss + cls.penalty * jnp.square(peak + log_total)
        return cls._mean(loss, labels), peak, numer, total

    @classmethod
    def _gradient(cls, prob: A, labels: A, log_total: A | None = None) -> A:
        """Differentiate the selected score, normalizer and optional penalty."""
        valid = labels != -1
        hit = jnp.arange(prob.shape[-1]) == labels[..., None]
        if cls.penalty:
            assert log_total is not None
            prob = prob * (1 + 2 * cls.penalty * log_total[..., None])
        return (prob - hit) * (valid / jnp.maximum(valid.sum(), 1))[..., None]

    @staticmethod
    @partial(jax.custom_vjp, nondiff_argnums=(2,))
    def _cached(scores: A, labels: A, rule: type[TargetRelativeLoss]) -> A:
        """Compute the loss without keeping a gradient during evaluation."""
        return rule._statistics(scores, labels)[0]

    @staticmethod
    def _forward(
        scores: A, labels: A, rule: type[TargetRelativeLoss]
    ) -> tuple[A, tuple[A, ...]]:
        """Choose which row statistics to retain until backpropagation."""
        loss, peak, numer, total = rule._statistics(scores, labels)
        assert numer is not None and total is not None
        dtype = jnp.zeros((), scores.dtype)
        if rule.save == "normalizer":
            return loss, (dtype, labels, scores, peak, jnp.log(total))
        if rule.save == "numerator":
            return loss, (dtype, labels, numer, total)
        prob = numer / total[..., None]
        if rule.save == "gradient":
            return loss, (dtype, rule._gradient(prob, labels, peak + jnp.log(total)))
        return loss, (dtype, labels, prob)

    @staticmethod
    def _backward(
        rule: type[TargetRelativeLoss], saved: tuple[A, ...], g: A
    ) -> tuple[A, None]:
        """Recover the chosen derivative and round only after applying the incoming scale."""
        if rule.save == "gradient":
            grad = saved[1]
        else:
            _, labels, prob = saved[:3]
            if rule.save == "normalizer":
                centered = prob.astype(jnp.float32) - saved[3][..., None]
                prob = jnp.exp(centered - saved[4][..., None])
            elif rule.save == "numerator":
                prob = prob / saved[3][..., None]
            grad = rule._gradient(prob, labels)
        return (grad * g).astype(saved[0].dtype), None


TargetRelativeLoss._cached.defvjp(
    TargetRelativeLoss._forward, TargetRelativeLoss._backward
)


class MaximumRelativeLoss(TargetRelativeLoss):
    r"""Normalize each row relative to its maximum, then subtract the shifted target.

    For a token with target class $t$, cross-entropy uses only one log
    probability. This rule reads the target score $z_t$ while JAX finds the
    largest class score $m$. It subtracts $m$ from each score $z_i$ to get
    $u_i$.

    $$
    m=\max_i z_i,\qquad u_i=z_i-m,\qquad
    \ell=\log\sum_i e^{u_i}-u_t .
    $$

    Every exponential is at most one, which prevents overflow. Once the sum
    is available, the rule subtracts just the shifted target score $u_t$. It
    never needs to write a log probability for every class.

    References:
        theseus.model.loss.cross_entropy computes the original loss.
    """

    center = True


class BlockLoss(TargetRelativeLoss):
    r"""Merge log denominators from groups of 256 classes each.

    With a large vocabulary, computing one token's loss requires a sum
    across many classes. This rule divides the classes into groups $B_k$ of
    256. Each group independently subtracts the target score $z_t$ from its
    scores $z_i$ and computes the logarithm $L_k$ of its exponential sum.

    $$
    L_k=\log\sum_{i\in B_k}e^{z_i-z_t},\qquad
    \ell=\log\sum_k e^{L_k}.
    $$

    Unused positions in the last group have score $-\infty$, so they
    contribute zero. The groups can run in parallel, but combining their
    results adds a second pass over the group totals and can change
    rounding.

    References:
        [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)
        describes merging partial normalizers. This version merges them
        in log space.
    """

    blocks = True


class SaveProbabilities(MaximumRelativeLoss):
    r"""Save class probabilities for the backward pass.

    Cross-entropy uses the target class $t$ in the forward pass, but its
    gradient depends on the probability $p_i$ of every class $i$. This rule
    computes those probabilities from scores $z_i$ while the exponential sum
    is available. For a mean loss $L$ over $N$ labeled tokens, the gradient
    subtracts one from the target probability before dividing by $N$.

    $$
    p_i=\frac{e^{z_i}}{\sum_j e^{z_j}},\qquad
    \frac{\partial L}{\partial z_i}=\frac{p_i-\mathbf{1}_{i=t}}{N}.
    $$

    The backward pass can read the probabilities directly without evaluating
    softmax again. This costs one 32-bit float per class per token until the
    backward pass. Ignored tokens contribute no gradient.

    References:
        theseus.model.unembed.scan_rows computes this derivative immediately.
        This rule retains the probabilities for the backward pass.
    """

    save = "probabilities"


class SaveNormalizer(MaximumRelativeLoss):
    r"""Keep the input and two scalars per row, then recompute probabilities.

    The backward pass needs the probability $p_i$ for every class. Storing
    all those probabilities in 32-bit floats can take more space than the
    original scores $z_i$. This rule keeps the scores in their original type
    and saves two numbers per token, the maximum $m$ and the logarithm $L$
    of the shifted exponential sum.

    $$
    m=\max_i z_i,\qquad L=\log\sum_j e^{z_j-m},\qquad
    p_i=e^{(z_i-m)-L}.
    $$

    The backward pass repeats one exponential per class. It can recover each
    probability independently because it already knows $m$ and $L$.

    References:
        [JAX gradient checkpointing](https://docs.jax.dev/en/latest/gradient-checkpointing.html)
        describes the tradeoff between saving intermediates and recomputing
        them. This rule chooses the two scalars explicitly.
    """

    save = "normalizer"


class SaveNumerator(MaximumRelativeLoss):
    r"""Keep shifted exponentials and their sum until the backward pass.

    To compute a token's loss, the forward pass already subtracts the
    largest score from each class score $z_i$, takes exponentials $u_i$ and
    adds them to get $S$. This rule saves those values for the backward
    pass.

    $$
    u_i=e^{z_i-\max_j z_j},\qquad S=\sum_j u_j,\qquad p_i=u_i/S .
    $$

    When the backward pass needs each class probability $p_i$, it only has
    to divide by $S$. Avoiding another round of exponentials costs one
    32-bit float per score and one sum per token.

    References:
        [T5X losses](https://github.com/google-research/t5x/blob/main/t5x/losses.py)
        also retain shifted exponentials and their sum for cross-entropy.
    """

    save = "numerator"


class SaveLossGradient(MaximumRelativeLoss):
    r"""Prepare the full score derivative while the probabilities are available.

    Once the forward pass knows the probability $p_i$ of each class and the
    target $t$, it can compute the derivative $d_i$ of mean cross-entropy
    with respect to each score $z_i$. It subtracts one for the target class
    and divides by the number $N$ of labeled tokens.

    $$
    d_i=\frac{p_i-\mathbf{1}_{i=t}}{N},\qquad
    \frac{\partial J}{\partial z_i}=g\,d_i .
    $$

    This rule stores $d_i$ in a 32-bit array with the same shape as the
    scores. Ignored tokens have zero derivative. When the backward pass
    arrives, it only needs to multiply by $g$, the derivative of the final
    loss $J$ with respect to mean cross-entropy.

    References:
        theseus.model.unembed.scan_rows forms the score derivative during
        the forward pass of the tiled loss.
    """

    save = "gradient"


class PenalizedLoss(TargetRelativeLoss):
    r"""Share a log denominator between cross-entropy and a squared penalty.

    The model can add a penalty for large values of $L$, the logarithm of
    the sum of exponentials of the class scores $z_i$. Computing the penalty
    separately repeats a sum over the vocabulary. This rule computes
    cross-entropy $a$ relative to the target score $z_t$, then adds that
    score back to recover $L$.

    $$
    a=\log\sum_i e^{z_i-z_t},\qquad L=a+z_t,\qquad
    \ell=a+10^{-4}L^2 .
    $$

    The rule matches a penalty coefficient of $0.0001$. It adds the penalty
    to each labeled token's loss before averaging, which can change
    rounding.

    References:
        [T5X losses](https://github.com/google-research/t5x/blob/main/t5x/losses.py)
        define the squared log-denominator penalty called z-loss.
        This rule matches the coefficient 0.0001.
    """

    penalty = 1.0e-4

    @staticmethod
    def match(scores: A, labels: A) -> A:
        """Find cross-entropy plus a penalty on the log denominator.

        Args:
            scores: One score for each class.
            labels: Target indices, with -1 for ignored rows.

        Returns:
            Cross-entropy plus 0.0001 times the mean squared log denominator.
        """
        lse = jax.nn.logsumexp(scores.astype(jnp.float32), axis=-1)
        return cross_entropy(scores, labels) + 1.0e-4 * TargetRelativeLoss._mean(
            jnp.square(lse), labels
        )


class CenteredPenalty(PenalizedLoss):
    r"""Shift by the maximum when computing both the loss and penalty.

    Cross-entropy and the squared penalty both need a sum over class scores
    $z_i$. This rule subtracts the largest score $m$ before taking
    exponentials so none can overflow. It computes the logarithm $a$ of
    their sum once.

    $$
    m=\max_i z_i,\qquad a=\log\sum_i e^{z_i-m},\qquad
    \ell=a-(z_t-m)+10^{-4}(a+m)^2 .
    $$

    Cross-entropy uses the shifted target score $z_t-m$, which avoids
    subtracting two large values when the target is near the maximum. Only
    the penalty needs the original logarithm $a+m$. Averaging the combined
    loss can change rounding.

    References:
        [T5X losses](https://github.com/google-research/t5x/blob/main/t5x/losses.py)
        combine shifted log-softmax with a penalty on the unshifted
        log denominator.
    """

    center = True


class SavePenaltyGradient(CenteredPenalty):
    r"""Save the combined score gradient for cross-entropy and its penalty.

    For class scores $z_i$ and target $t$, both cross-entropy and the
    squared penalty depend on the logarithm $L$ of the exponential sum. The
    derivative of $L$ with respect to a score is its softmax probability
    $p_i$. This lets the forward pass combine both derivatives by scaling
    each probability once.

    $$
    L=\log\sum_j e^{z_j},\qquad
    \frac{\partial (L-z_t+10^{-4}L^2)}{\partial z_i}
    =(1+2\cdot10^{-4}L)p_i-\mathbf{1}_{i=t}.
    $$

    The rule divides by the number of labeled tokens and stores one 32-bit
    derivative per score. Ignored tokens have zero derivative. The backward
    pass only has to scale this array by the incoming gradient, so it never
    needs to differentiate the two sums separately.

    References:
        [T5X losses](https://github.com/google-research/t5x/blob/main/t5x/losses.py)
        derive the probability multiplier contributed by z-loss.
    """

    save = "gradient"
