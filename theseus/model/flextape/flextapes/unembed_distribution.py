"""Compute entropy and KL divergence from the mean of shifted scores.

For scores x, let z = x - max(x), L = log(sum(exp(z))) and p = exp(z - L).
Then entropy is L - sum(p * z). For teacher and student scores, subtract
their shifted scores before taking the mean under the teacher distribution.
Both distributions receive gradients. Changing reduction order can affect
rounding, particularly when teacher and student are almost identical.
"""

from functools import partial
from typing import ClassVar
import jax
import jax.numpy as jnp

from ..base import FlexTape

A = jax.Array
Saved = tuple[A, A | None, A, A | None]


class DistributionMoments(FlexTape):
    r"""Share entropy and divergence statistics across forward and backward passes.

    Entropy and KL divergence usually start by calculating a log probability for
    every class. Both quantities only need a weighted average and a correction
    that is the same for every class. For scores $z_i$, the probabilities $p_i$
    supply the weights.

    $$
    p_i=\frac{e^{z_i}}{\sum_j e^{z_j}},\qquad
    \mathbb E_p[u]=\sum_i p_i u_i .
    $$

    The rules below subtract the largest score from each row for numerical
    stability. For entropy, $u_i$ is the shifted score. For KL divergence, it is
    the difference between the teacher’s and student’s shifted scores. Applying
    the correction once per row avoids a separate array of log probabilities.

    References:
        [JAX softmax](https://docs.jax.dev/en/latest/_autosummary/jax.nn.softmax.html)
        defines the class probabilities in both expressions.
    """

    save: ClassVar[bool | None] = None

    @staticmethod
    def _normalize(x: A) -> tuple[A, A, A]:
        """Return the log denominator, probabilities and scores relative to their maximum."""
        scores = x.astype(jnp.float32)
        shifted = scores - jax.lax.stop_gradient(scores.max(-1, keepdims=True))
        numer = jnp.exp(shifted)
        total = numer.sum(-1)
        return jnp.log(total), numer / total[..., None], shifted

    @staticmethod
    def _moments(x: A, y: A | None) -> tuple[A, A, A]:
        """Take the probability-weighted mean and center the gradient around it."""
        log_total, p, gap = DistributionMoments._normalize(x)
        if y is not None:
            other, _, student = DistributionMoments._normalize(y)
            gap = gap - student
        mean = (p * gap).sum(-1)
        if y is None:
            return log_total - mean, p, mean[..., None] - gap
        return mean + (other - log_total), p, gap - mean[..., None]

    @staticmethod
    @partial(jax.custom_vjp, nondiff_argnums=(2,))
    def _distribution(x: A, y: A | None, save: bool) -> A:
        """Compute the objective for inference without storing a derivative."""
        return DistributionMoments._moments(x, y)[0]

    @staticmethod
    def _forward(x: A, y: A | None, save: bool) -> tuple[A, Saved]:
        """Save the derivatives and input dtypes, or the inputs needed to recompute them."""
        value, p, centered = DistributionMoments._moments(x, y)
        if save:
            first = p * centered
            second = None if y is None else jax.nn.softmax(y.astype(jnp.float32)) - p
            x = jnp.zeros((), x.dtype)
            y = None if y is None else jnp.zeros((), y.dtype)
        else:
            first, second = x, y
        return value, (first, second, x, y)

    @staticmethod
    def _backward(save: bool, state: Saved, g: A) -> tuple[A, A | None]:
        """Apply the incoming derivative for each token before rounding."""
        first, second, x, y = state
        if not save:
            _, p, centered = DistributionMoments._moments(x, y)
            first = p * centered
            if y is not None:
                second = jax.nn.softmax(y.astype(jnp.float32)) - p
        scale = g[..., None]
        dx = (first * scale).astype(x.dtype)
        if y is None or second is None:
            return dx, None
        return dx, (second * scale).astype(y.dtype)


DistributionMoments._distribution.defvjp(
    DistributionMoments._forward, DistributionMoments._backward
)


class Entropy(DistributionMoments):
    r"""Compute categorical entropy from the expected score and log denominator.

    The usual expression for entropy $H$ computes both softmax and log-softmax
    from the same scores $z_i$. Every class shares the same denominator. This
    rule subtracts the largest score for numerical stability and computes each
    probability $p_i$ from the shifted scores $u_i$.

    $$
    u_i=z_i-\max_j z_j,\qquad
    H=-\sum_i p_i\log p_i
    =\log\sum_i e^{u_i}-\sum_i p_i u_i .
    $$

    Since the probabilities sum to one, the log of the denominator contributes
    exactly once. JAX can therefore compute entropy without evaluating
    log-softmax separately. The new order of operations can change rounding.

    References:
        [JAX log-softmax](https://docs.jax.dev/en/latest/_autosummary/jax.nn.log_softmax.html)
        supplies the log probabilities in the original entropy expression.
    """

    @staticmethod
    def match(scores: A) -> A:
        """Recognize the negative expected log probability.

        Args:
            scores: An array with classes on its final axis.

        Returns:
            One entropy per distribution.
        """
        z = scores.astype(jnp.float32)
        return -(jax.nn.softmax(z) * jax.nn.log_softmax(z)).sum(-1)

    @classmethod
    def run(cls, scores: A) -> A:
        """Compute entropy using a single set of probabilities.

        Args:
            scores: One score per class, before softmax.

        Returns:
            The entropy along the final axis, in natural units.
        """
        if cls.save is None:
            return cls._moments(scores, None)[0]
        return cls._distribution(scores, None, cls.save)


class SaveEntropyGradient(Entropy):
    r"""Save the full entropy derivative for reverse-mode differentiation.

    The forward pass already computes the probability $p_i$ of each class and
    the mean score to get the entropy $H$. This rule uses both while they are
    available to compute the derivative $d_i$ with respect to each score $z_i$.

    $$
    d_i=\frac{\partial H}{\partial z_i}
    =p_i\left(\sum_j p_j z_j-z_i\right),\qquad
    \frac{\partial L}{\partial z_i}=\frac{\partial L}{\partial H}d_i .
    $$

    When the backward pass supplies the gradient of the loss $L$ with respect to
    entropy, JAX only needs to multiply. That saves it from rebuilding the
    probabilities and the mean, at the cost of keeping one float32 derivative
    per class per token.

    References:
        [JAX gradient checkpointing](https://docs.jax.dev/en/latest/gradient-checkpointing.html)
        explains the storage cost of retaining forward results. This rule
        explicitly retains the entropy gradient.
    """

    save = True


class ReplayEntropy(Entropy):
    r"""Recompute the expected score during reverse-mode differentiation.

    Saving the entropy derivative for every class costs one float32 array as
    large as the scores. This rule keeps the original scores $z_i$ instead. The
    backward pass uses them to reconstruct the probabilities $p_i$ and the mean
    score $\mu$ needed to differentiate entropy $H$.

    $$
    p_i=\operatorname{softmax}(z)_i,\qquad
    \mu=\sum_j p_j z_j,\qquad
    \frac{\partial H}{\partial z_i}=p_i(\mu-z_i).
    $$

    Recomputing softmax and the mean takes extra work. The memory saving is
    largest when the model already needs the scores elsewhere or stores them at
    lower precision.

    References:
        [JAX gradient checkpointing](https://docs.jax.dev/en/latest/gradient-checkpointing.html)
        describes this tradeoff. Here a custom backward pass chooses
        which values to recompute.
    """

    save = False


class Divergence(DistributionMoments):
    r"""Compute teacher-to-student KL divergence using the expected score difference.

    The usual KL divergence compares the log probabilities of every class under
    the teacher and the student. Let $t_i$ and $s_i$ be their scores and $p_i$
    and $q_i$ their probabilities. Within each model, all classes share one log
    denominator $L$.

    $$
    L(z)=\log\sum_i e^{z_i},\qquad
    D_{\mathrm{KL}}(p\Vert q)=
    \sum_i p_i(t_i-s_i)+L(s)-L(t).
    $$

    This rule averages the score differences using the teacher’s probabilities.
    It then adds the difference between the two log denominators once per token,
    avoiding two arrays of log probabilities. Each model’s scores are shifted by
    their own maximum for stability. Rounding can still matter when the
    distributions nearly agree.

    References:
        [Multiverse Computing's distillation report](https://huggingface.co/blog/MultiverseComputingCAI/efficient-knowledge-distillation)
        discusses the memory cost of vocabulary-wide KL loss. This rule
        keeps all classes and differentiates both distributions.
    """

    @staticmethod
    def match(teacher: A, student: A) -> A:
        """Find the expected log probability ratio under a teacher distribution.

        Args:
            teacher: The teacher's scores for each class.
            student: The student's scores for the same classes.

        Returns:
            The KL divergence for each token.
        """
        t = teacher.astype(jnp.float32)
        s = student.astype(jnp.float32)
        return (
            jax.nn.softmax(t) * (jax.nn.log_softmax(t) - jax.nn.log_softmax(s))
        ).sum(-1)

    @classmethod
    def run(cls, teacher: A, student: A) -> A:
        """Share the probability calculation between the mean and the derivative.

        Args:
            teacher: Scores for the reference distribution.
            student: Scores for the distribution compared with it.

        Returns:
            The divergence along the last axis in natural units.
        """
        if teacher.shape[-1] != student.shape[-1]:
            return cls.match(teacher, student)
        t, s = jnp.broadcast_arrays(teacher, student)
        if cls.save is None:
            return cls._moments(t, s)[0]
        return cls._distribution(t, s, cls.save)


class SaveDivergenceGradients(Divergence):
    r"""Save both KL derivatives for reverse-mode differentiation.

    The forward pass already computes the gap $r_i$ between teacher and student
    scores $t_i$ and $s_i$ and its average under the teacher. This rule uses
    them immediately to differentiate the KL divergence $D$. The teacher and
    student assign probabilities $p_i$ and $q_i$ to class $i$.

    $$
    r_i=t_i-s_i,\qquad
    \frac{\partial D}{\partial t_i}=p_i\left(r_i-\sum_j p_j r_j\right),
    \qquad
    \frac{\partial D}{\partial s_i}=q_i-p_i .
    $$

    The backward pass only multiplies each derivative by the incoming gradient
    for that token. This avoids repeating the probability calculations, but it
    keeps two float32 arrays as large as the scores until backpropagation.

    References:
        [JAX gradient checkpointing](https://docs.jax.dev/en/latest/gradient-checkpointing.html)
        describes the cost of retaining intermediates. This rule keeps
        both KL derivatives explicitly.
    """

    save = True


class ReplayDivergence(Divergence):
    r"""Recompute both KL derivatives during reverse-mode differentiation.

    Keeping both derivatives of KL divergence $D$ requires two float32 arrays,
    each with one entry per token and class. This rule saves the original
    teacher and student scores $t_i$ and $s_i$ instead. The backward pass
    rebuilds their probabilities $p_i$ and $q_i$ and the teacher’s weighted mean
    score difference $\mu$.

    $$
    \mu=\sum_j p_j(t_j-s_j),\qquad
    \frac{\partial D}{\partial t_i}=p_i(t_i-s_i-\mu),\qquad
    \frac{\partial D}{\partial s_i}=q_i-p_i .
    $$

    This repeats both softmax calculations and the weighted average. It can save
    memory when the original scores use fewer than 32 bits or another operation
    already keeps them alive.

    References:
        [JAX gradient checkpointing](https://docs.jax.dev/en/latest/gradient-checkpointing.html)
        describes trading saved arrays for recomputation. This rule
        specifies the backward calculation directly.
    """

    save = False
