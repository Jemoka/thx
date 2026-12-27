"""Skip masked actions in a clipped policy loss with a frozen reference."""

from collections.abc import Iterable
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from .fusion_gather import MaskedGather
from .fusion_rows import SparseLoss
from .fusion_scores import ReplayScores, SelectFirst


class ActionRows(SparseLoss):
    r"""Skip prompt tokens when computing the clipped PPO loss.

    A prompt can be much longer than the generated answer. The usual loss scores
    both with two models, then ignores the prompt. For each generated token, let
    $p$, $p_{\rm old}$ and $p_{\rm ref}$ be its probabilities under the current,
    previous and frozen reference policies. With reward $A$ as the advantage,
    that token contributes

    $$
    \begin{aligned}
    r &= p/p_{\rm old}, & d &= \log(p_{\rm ref}/p), \\
    L &= -\min\{rA,\operatorname{clip}(r,0.8,1.2)A\}
         + 0.04(e^d-1-d).
    \end{aligned}
    $$

    This rule selects the same generated tokens for both models before
    projecting them onto the vocabulary. It fills unused rows with ignored
    tokens. If the generated tokens do not fit, it projects the full batch.
    Either way, the loss averages over generated tokens and returns zero for an
    empty answer.

    References:
        [Schulman et al., PPO](https://arxiv.org/abs/1707.06347), equation 7,
        gives the clipped objective. [DeepSeekMath](https://arxiv.org/abs/2402.03300),
        equation 4, uses Schulman’s sampled KL penalty. The constants here
        belong to the matcher.
    """

    SCORE = staticmethod(MaskedGather.match)
    REFERENCE = staticmethod(MaskedGather.match)
    COMBINE = False
    ACCURATE = False

    @classmethod
    def _policy(
        cls,
        x: Array,
        w: Array,
        rx: Array,
        rw: Array,
        old: Array,
        reward: Array,
        labels: Array,
        actions: Array,
    ) -> Array:
        """Compute clipped policy improvement and the sampled reference penalty."""
        reference = jax.lax.stop_gradient(rx @ rw.T)
        new = cls.SCORE(x @ w.T, labels)[..., 0]
        ref = cls.REFERENCE(reference, labels)[..., 0]
        mask = actions.astype(jnp.float32)
        count = jnp.maximum(mask.sum(), 1.0)
        ratio = jnp.where(actions, jnp.exp(new - old), 1.0)
        advantage = reward * mask
        surrogate = -jnp.minimum(
            ratio * advantage, jnp.clip(ratio, 0.8, 1.2) * advantage
        )
        penalty = (ref - new) * mask
        excess = jnp.expm1(penalty) if cls.ACCURATE else jnp.exp(penalty) - 1.0
        kl = (excess - penalty) * mask
        if cls.COMBINE:
            return (surrogate * mask + 0.04 * kl).sum() / count
        return (surrogate * mask).sum() / count + 0.04 * (kl.sum() / count)

    @classmethod
    def match_inputs(cls, producers: Any) -> Iterable[tuple[Any, ...]]:
        """Identify two compatible projections with a shared token layout.

        Args:
            producers: JAX operations that created the candidate values.

        Yields:
            Policy and reference features and weights, old scores, rewards,
            target token IDs and a Boolean action mask.
        """
        types = {
            v.aval
            for eq in producers.values()
            for v in eq.invars
            if isinstance(v.aval, jax.core.ShapedArray)
        }
        for x, w, y in super().match_inputs(producers):
            mask = y.update(dtype=jnp.bool_)
            if mask in types:
                floating = [
                    a
                    for a in types
                    if a.shape == y.shape and jnp.issubdtype(a.dtype, jnp.floating)
                ]
                for old in floating:
                    for reward in floating:
                        yield x, w, x, w, old, reward, y, mask

    @staticmethod
    def match(*args: Array) -> Array:
        """Find the scalar PPO loss with the default clipping and KL weights.

        Args:
            *args: Features and weights for each policy, previous action scores,
                rewards, target IDs and action mask.

        Returns:
            The mean clipped loss plus the sampled KL penalty.
        """
        return ActionRows._policy(*args)

    @classmethod
    def run(cls, *args: Array) -> Array:
        """Gather matching rows for both policies, or keep all rows if necessary.

        Args:
            *args: Features and weights for each policy, previous action scores,
                rewards, target IDs and action mask.

        Returns:
            Scalar loss averaged over every generated action.
        """
        limit = cls._capacity(args[-1])

        def compact(*inputs: Array) -> Array:
            """Keep both policies aligned while leaving the vocabulary tables intact."""
            mask = inputs[-1]
            idx = cls._positions(mask, limit)
            x, w, rx, rw, old, reward, labels, actions = inputs
            return cls._policy(
                cls._take(x, idx, mask.ndim),
                w,
                cls._take(rx, idx, mask.ndim),
                rw,
                cls._take(old, idx, mask.ndim),
                cls._take(reward, idx, mask.ndim),
                cls._take(labels, idx, mask.ndim),
                cls._take(actions, idx, mask.ndim),
            )

        result: Array = jax.lax.cond(
            args[-1].sum() <= limit, compact, cls._policy, *args
        )
        return result


class SelectActions(ActionRows):
    r"""Select each action's score before normalization.

    The policy loss uses the log probability of the generated token $y$.
    Computing log-softmax for every token in the vocabulary subtracts the same
    number from every score $s_j$, even though the loss reads just one result.

    $$
    \log\operatorname{softmax}(s)_y = s_y - \log\sum_j e^{s_j}.
    $$

    This rule selects $s_y$ first for both the current policy and the frozen
    reference. Each model still sums over the vocabulary, but now it subtracts
    the log of that sum only once per generated token.

    References:
        ``ActionRows`` defines the clipped objective. ``SelectFirst.run``
        supplies the selected log probability for both policies.
    """

    SCORE = staticmethod(SelectFirst.run)
    REFERENCE = staticmethod(SelectFirst.run)


class ReplayActions(SelectActions):
    r"""Rebuild the policy probabilities while differentiating each action.

    The current policy needs the probability of every token to differentiate the
    log probability of the chosen action $y$. Keeping those probabilities until
    the backward pass can cost as much memory as the scores $s$ themselves.

    $$
    p = \operatorname{softmax}(s),\qquad
    \frac{\partial \log p_y}{\partial s_j} = \mathbf{1}_{j=y} - p_j.
    $$

    This rule saves the scores and recomputes the probabilities $p$ during the
    backward pass. It pays for another softmax to avoid keeping both arrays. The
    frozen reference needs no gradient.

    References:
        ``SelectActions`` selects the action. ``ReplayScores.run`` implements
        the derivative for the current policy.
    """

    SCORE = staticmethod(ReplayScores.run)


class SumActions(ReplayActions):
    r"""Accumulate both terms of the action loss in a single sum.

    The policy loss normally averages the clipped loss $L_i$ and the reference
    penalty $K_i$ separately. Both averages cover the same generated tokens $I$
    and use the same divisor $N=\max(1,|I|)$.

    $$
    \frac{\sum_{i\in I} L_i}{N} + 0.04\frac{\sum_{i\in I} K_i}{N}
    = \frac{\sum_{i\in I}(L_i + 0.04 K_i)}{N}.
    $$

    This rule adds the weighted penalty to each token’s loss first. JAX can then
    sum over the tokens once and divide once. Changing the order can affect
    rounding.

    References:
        ``ActionRows`` defines both terms and the action mask.
    """

    COMBINE = True


class StableSumActions(SumActions):
    r"""Keep precision when policy and reference probabilities nearly agree.

    When the policy and the frozen reference assign nearly the same
    probabilities $p$ and $q$ to an action, their log probabilities differ by a
    small amount $d$. Rounding $e^d$ to one before subtracting one can erase
    that difference.

    $$
    d=\log q-\log p,\qquad K=(e^d-1)-d=\operatorname{expm1}(d)-d.
    $$

    This rule calls ``expm1`` to compute the small difference directly. The
    penalty $K$ still requires a final subtraction of $d$, so some rounding
    error can remain.

    References:
        [DeepSeekMath](https://arxiv.org/abs/2402.03300), equation 4,
        uses Schulman’s k3 estimator. This rule evaluates it with ``expm1``.
    """

    ACCURATE = True
