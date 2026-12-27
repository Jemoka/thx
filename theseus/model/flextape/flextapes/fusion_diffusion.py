"""Compute inverse-noise-weighted prediction losses for masked tokens."""

from collections.abc import Iterable
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from .fusion_gather import MaskedGather
from .fusion_rows import SequenceRows, SparseLoss
from .fusion_scores import ReplayScores


class MaskedRows(SparseLoss):
    r"""Skip unlabeled tokens when possible while counting every real token.

    The model normally scores every token, even though only masked tokens
    contribute to the loss. In sequence $b$, each token has probability $t_b>0$
    of being masked. Let $M_b$ contain the masked positions and $p_{bi}$ be the
    probability assigned to the correct token at position $i$. The loss still
    counts every non-padding token in $N$.

    $$
    L = -\frac{1}{\max(1,N)}
        \sum_b \sum_{i\in M_b} \frac{\log p_{bi}}{t_b}.
    $$

    This FlexTape puts the masked tokens from the whole batch into a smaller
    matrix. Each token keeps its original noise level. Ignored tokens fill any
    spare rows and contribute zero to the sum. If the masked tokens do not fit,
    the rule scores the full batch.

    References:
        [LLaDA](https://arxiv.org/abs/2502.09992) weights masked tokens by
        inverse noise level. ``theseus.model.models.bert.Bert.loss`` also
        handles padding.
    """

    SCORE = staticmethod(MaskedGather.match)

    @classmethod
    def match_inputs(cls, producers: Any) -> Iterable[tuple[Any, ...]]:
        """Find projections with one label and padding flag per token.

        Args:
            producers: Operations producing the candidate values.

        Yields:
            Features, weights, labels, per-sequence noise level and padding mask.
        """
        levels = {
            a.aval
            for eq in producers.values()
            for a in eq.invars
            if isinstance(a.aval, jax.core.ShapedArray)
            and a.aval.shape[-1:] == (1,)
            and jnp.issubdtype(a.aval.dtype, jnp.floating)
        }
        for x, w, y in super().match_inputs(producers):
            for level in levels:
                if level.shape[:-1] == y.shape[:-1]:
                    yield x, w, y, level, y.update(dtype=jnp.bool_)

    @staticmethod
    def match(x: Array, w: Array, y: Array, level: Array, padding: Array) -> Array:
        """Find a masked prediction loss divided by the corruption probability.

        Args:
            x: Token features.
            w: Vocabulary weights.
            y: Targets with -1 at ignored positions.
            level: One positive corruption probability per sequence.
            padding: True for each real input token.

        Returns:
            Weighted loss divided by the number of real tokens.
        """
        return MaskedRows._evaluate(x, w, y, level, padding)

    @classmethod
    def _evaluate(
        cls, x: Array, w: Array, y: Array, level: Array, padding: Array
    ) -> Array:
        """Use the original padding count even when scoring only selected rows."""
        active = y != -1
        lp = cls.SCORE(x @ w.T, jnp.where(active, y, 0))[..., 0]
        return jnp.where(active, -lp / level, 0.0).sum() / jnp.maximum(padding.sum(), 1)

    @classmethod
    def run(cls, *args: Array) -> Array:
        """Use the full batch if the compact projection would omit any target.

        Args:
            *args: Token features, vocabulary weights, labels, noise levels and mask.

        Returns:
            Mean weighted loss over the original non-padding tokens.
        """
        y = args[2]
        limit = cls._capacity(y)

        def compact(
            x: Array, w: Array, y: Array, level: Array, padding: Array
        ) -> Array:
            """Gather each label with the noise level of its original sequence."""
            ids = cls._positions(y != -1, limit)
            return cls._evaluate(
                cls._take(x, ids, y.ndim),
                w,
                cls._take(y, ids, y.ndim),
                cls._take(jnp.broadcast_to(level, y.shape), ids, y.ndim),
                padding,
            )

        return cls._branch((y != -1).sum() <= limit, compact, cls._evaluate, args)


class EarlyMaskedRows(MaskedRows):
    r"""Compute gradients of the masked loss during the forward pass.

    The loss can score a subset of tokens or the full batch. Either way, JAX may
    keep the vocabulary scores until the backward pass. This rule computes the
    derivatives of the scalar loss $L$ while those scores are still available.
    It saves the derivatives with respect to the features $X$, weights $W$ and
    noise levels $t$.

    $$
    g\,\nabla_{X,W,t} L =
    \left(g\nabla_X L,\ g\nabla_W L,\ g\nabla_t L\right).
    $$

    The backward pass only needs to multiply those derivatives by the incoming
    gradient $g$. This lets JAX release the scores earlier. Multiplying last can
    change rounding.

    References:
        ``theseus.model.models.bert.Bert.loss`` defines the weighted objective.
        [Liger Kernel](https://arxiv.org/abs/2410.10989) describes computing
        gradients during the forward pass for a scalar loss.
    """

    STAGED = True


class EarlyMaskedGather(EarlyMaskedRows):
    r"""Mask the derivative of the gathered log probability.

    Only the correct class $y$ contributes to the loss for a masked token.
    Selecting its log probability $u_y$ usually means that the backward pass
    starts with zeros and writes the incoming gradient $g$ at index $y$.

    $$
    g\,\frac{\partial u_y}{\partial u_j}=g\,\mathbf{1}_{j=y}.
    $$

    This rule compares each class index $j$ with $y$ to produce the same
    gradient. JAX can combine the comparison with the derivative of log-softmax,
    avoiding a separate write into an array of zeros.

    References:
        ``theseus.model.models.bert.Bert.loss`` defines the weighted objective.
        ``MaskedGather.run`` implements the index comparison.
    """

    SCORE = staticmethod(MaskedGather.run)


class EarlyMaskedReplay(EarlyMaskedRows):
    r"""Recompute probabilities for the inverse-noise-weighted loss.

    Computing the masked loss can leave one exponential per class in memory for
    the derivative of log-softmax. This rule recomputes the probabilities from
    the scores $s$ when it calculates the gradient. For label $y$ and masking
    probability $t$, the contribution before averaging is

    $$
    \frac{\partial}{\partial s_j}
    \left(-\frac{\log\operatorname{softmax}(s)_y}{t}\right)
    = \frac{\operatorname{softmax}(s)_j - \mathbf{1}_{j=y}}{t}.
    $$

    As in ``EarlyMaskedRows``, the rule computes this gradient during the
    forward pass. Repeating softmax lets JAX discard the earlier exponentials
    sooner.

    References:
        ``theseus.model.models.bert.Bert.loss`` defines the weighted objective.
        ``ReplayScores.run`` reconstructs the score gradients.
    """

    SCORE = staticmethod(ReplayScores.run)


class ReplaySequenceNoise(MaskedRows):
    r"""Factor the noise weight out of each sequence's sum.

    The usual loss divides each masked token’s contribution by the same masking
    probability $t$ within a sequence. This rule adds up the negative log
    probabilities first. Here $M$ contains the masked positions and $p_i$ is the
    probability of the correct token at position $i$.

    $$
    \sum_{i\in M}\frac{-\log p_i}{t}
    = -\frac{1}{t}\sum_{i\in M}\log p_i.
    $$

    That leaves one division per sequence, which can change rounding. The
    backward pass also recomputes probabilities from the scores so it can avoid
    keeping the forward pass’s exponentials in memory.

    References:
        ``theseus.model.models.bert.Bert.loss`` defines the weighted objective.
        ``ReplayScores.run`` reconstructs the score gradients.
    """

    SHORT = False
    SCORE = staticmethod(ReplayScores.run)

    @classmethod
    def _evaluate(
        cls, x: Array, w: Array, y: Array, level: Array, padding: Array
    ) -> Array:
        """Factor out the common weight before summing sequences."""
        active = y != -1
        lp = cls.SCORE(x @ w.T, jnp.where(active, y, 0))[..., 0]
        subtotal = jnp.where(active, -lp, 0.0).sum(-1, keepdims=True)
        return (subtotal / level).sum() / jnp.maximum(padding.sum(), 1)

    @classmethod
    def run(cls, *args: Array) -> Array:
        """Apply the shared noise factor once per sequence.

        Args:
            *args: Features, vocabulary weights, labels, noise levels and token mask.

        Returns:
            Weighted loss divided by the original count of real tokens.
        """
        if not cls.SHORT:
            return cls._evaluate(*args)
        x, w, y, level, padding = args
        fits, h, t = SequenceRows.select(
            x.reshape(-1, *x.shape[-2:]), y.reshape(-1, y.shape[-1])
        )
        result: Array = jax.lax.cond(
            fits,
            lambda: cls._evaluate(h, w, t, level.reshape(-1, 1), padding),
            lambda: cls._evaluate(*args),
        )
        return result


class ShortSequenceNoise(ReplaySequenceNoise):
    r"""Score at most half of each sequence when all its labels fit.

    The model can spend most of the vocabulary projection scoring tokens with no
    label. This rule gives each sequence of length $T$ half as many rows, with a
    minimum of one. It puts the labeled positions $M$ into those rows and fills
    any gaps with ignored tokens. For target probabilities $p_i$ and masking
    probability $t$, the sequence contributes

    $$
    -\frac{1}{t}\sum_{i\in M}\log p_i,
    \qquad |M|\leq\max(1,\lfloor T/2\rfloor).
    $$

    If even one sequence has too many labels, the rule scores the full batch so
    it never drops a label. In both cases the loss still averages over all
    non-padding tokens.

    References:
        ``theseus.model.models.bert.Bert.loss`` defines the weighted objective.
    """

    SHORT = True
    SCORE = staticmethod(MaskedGather.match)


class ReplayShortNoise(ShortSequenceNoise):
    r"""Score fewer rows and recompute probabilities in the backward pass.

    Like ``ShortSequenceNoise``, this rule projects fewer tokens when the
    labeled positions $M$ fit in half of each sequence. It also keeps the scores
    $s_i$ so the backward pass can rebuild the probabilities for each label
    $y_i$. With masking probability $t$, the gradient before averaging is

    $$
    \frac{\partial L}{\partial s_{ij}} =
    \frac{\operatorname{softmax}(s_i)_j-\mathbf{1}_{j=y_i}}{t},
    \qquad i\in M.
    $$

    Recomputing softmax costs extra arithmetic but avoids keeping its
    exponentials for every class. This also applies when too many labels force
    the rule to score the full batch. Ignored tokens contribute no gradient.

    References:
        ``theseus.model.models.bert.Bert.loss`` defines the weighted objective.
        ``ReplayScores.run`` reconstructs the score gradients.
    """

    SCORE = staticmethod(ReplayScores.run)
