"""Compute token losses for a pointwise transformation of vocabulary scores.

A softcap maps each raw score s to b * tanh(s / a). With positive a
and b this function preserves order, so the maximum can be taken first.
If b is at most 64, summing exponentials in float32 is safe for any
int32-sized vocabulary. Skipping the maximum can still change rounding.
"""

from typing import ClassVar
import jax
import jax.numpy as jnp
from jax import lax
from jax.extend import core

from theseus.model.loss import cross_entropy
from theseus.model.unembed import (
    NUM_TOKENS_PER_PROJECTION_CHUNK,
    NUM_TOKENS_PER_TRANSFORMED_LOSS_CHUNK,
)
from ..slot import Capture, slots
from .unembed import ChunkedUnembed
from .unembed_projection import A, Pair, VocabularyProjection


class TransformedProjection(VocabularyProjection):
    r"""Process scores in groups while keeping the transform local to each group.

    A model can change each vocabulary score before computing the loss. For a
    token with features $x$ and target $t$, the raw score for class $i$ comes
    from its weights $w_i$. Slot 0 captures the function $f$ that turns each
    raw score into the value used by softmax.

    $$
    s_i=x^\top w_i,\qquad z_i=f(s_i),\qquad
    \ell=\log\sum_i e^{z_i}-z_t .
    $$

    Applying $f$ to every token at once can leave a large array in memory
    until the backward pass. This FlexTape computes the loss and gradients for
    one group of tokens at a time. It can then discard the group's transformed
    scores when only the loss is needed.

    References:
        theseus.model.unembed.scan_rows applies the captured score
        function and its derivative to a group of complete rows.
    """

    match = staticmethod(ChunkedUnembed.match)
    loss_rows = NUM_TOKENS_PER_TRANSFORMED_LOSS_CHUNK
    gather: ClassVar[bool] = False
    replay: ClassVar[bool] = False
    shift: ClassVar[str] = "standard"

    @classmethod
    def _supports(cls, transform: Capture) -> bool:
        """Only move or omit the maximum for a proven increasing softcap."""
        ops = transform.operations
        if not ops:
            return False
        if cls.shift == "standard":
            return True
        if ops[0].primitive is lax.convert_element_type_p:
            ops = ops[1:]
        if tuple(op.primitive for op in ops) != (lax.div_p, lax.tanh_p, lax.mul_p):
            return False
        divisor = ops[0].invars[1]
        factor = next((v for v in ops[2].invars if isinstance(v, core.Literal)), None)
        return (
            isinstance(divisor, core.Literal)
            and float(divisor.val) > 0
            and factor is not None
            and float(factor.val) > 0
            and (cls.shift != "bounded" or float(factor.val) <= 64)
        )

    @classmethod
    def run(cls, x: A, w: A, targets: A) -> Pair:
        """Compute the loss with the transformation found in the model.

        Args:
            x: One feature vector per token.
            w: One vector per vocabulary entry.
            targets: Each token's label, or -1 to ignore it.

        Returns:
            Transformed scores and mean loss. Unsupported expressions keep
            the model's original calculation.
        """
        transform = slots[0]
        scores = transform(x @ w.T)
        if not cls._supports(transform):
            return scores, cross_entropy(scores, targets)
        return scores, cls._loss(x, w, targets, transform)

    @classmethod
    def _rows(
        cls, total: A, z: A, t: A, scale: A, size: int, transform: Capture | None
    ) -> Pair:
        """Compute a group of transformed scores and backpropagate before moving on."""
        assert transform is not None
        cap = transform
        group = max(1, size * NUM_TOKENS_PER_TRANSFORMED_LOSS_CHUNK // cls.loss_rows)

        def step(state: Pair, start: A | int, width: int = size) -> tuple[Pair, None]:
            """Replace the current score rows with the derivatives for those rows."""
            value, buf = state
            raw = lax.dynamic_slice_in_dim(buf, start, width, axis=1)
            labels = lax.dynamic_slice_in_dim(t, start, width, axis=1)
            valid = labels != -1
            index = jnp.where(valid, labels, 0)[..., None]
            scores, pull = jax.vjp(cap, raw)
            if cls.gather:
                selected = cap(jnp.take_along_axis(raw, index, -1))
            else:
                selected = jnp.take_along_axis(scores, index, -1)
            logits = scores.astype(jnp.float32)
            if cls.shift == "peak":
                peak = cap(raw.max(-1)).astype(jnp.float32)
                lse = peak + jnp.log(jnp.exp(logits - peak[..., None]).sum(-1))
            elif cls.shift == "bounded":
                lse = jnp.log(jnp.exp(logits).sum(-1))
            else:
                lse = jax.nn.logsumexp(logits, -1)
            losses = jnp.where(valid, lse - selected[..., 0].astype(jnp.float32), 0.0)
            for first in range(0, width, group):
                value += losses[:, first : first + group].sum(-1) * scale
            if cls.replay:
                repeated, pull = jax.vjp(cap, lax.optimization_barrier(raw))  # type: ignore[no-untyped-call]
                logits = repeated.astype(jnp.float32)
            probs = jnp.exp(logits - lse[..., None])
            hit = jnp.arange(raw.shape[-1]) == labels[..., None]
            grad = (probs - hit) * jnp.where(valid, scale, 0.0)[..., None]
            dz = pull(grad.astype(scores.dtype))[0]
            return (
                value,
                lax.dynamic_update_slice_in_dim(buf, dz, start, axis=1),
            ), None

        chunks, last = divmod(t.shape[-1], size)
        state = total, z
        if chunks:
            state, _ = lax.scan(step, state, jnp.arange(chunks) * size)
        if last:
            state, _ = step(state, chunks * size, last)
        return state


class CapMaximum(TransformedProjection):
    r"""Take the maximum raw score, then apply the increasing softcap.

    Softmax usually subtracts the largest transformed score to keep the
    exponentials from overflowing. A softcap limits each raw score $s_i$ using
    a smooth function. With positive scales $a$ and $b$, the cap preserves
    the order of the raw scores.

    $$
    f(s)=b\tanh(s/a),\qquad \max_i f(s_i)=f\!\left(\max_i s_i\right).
    $$

    This FlexTape finds the largest raw score for each token and applies the
    cap to that value. The maximum can then be computed independently of the
    transformed array. The softmax sum still needs every capped score.

    References:
        [Gemma 2](https://arxiv.org/abs/2408.00118) uses this softcap
        with equal scales. Moving the maximum is a separate optimization.
    """

    shift = "peak"


class BoundedSoftcap(TransformedProjection):
    r"""Skip the maximum subtraction for scores bounded by 64 in magnitude.

    Softmax usually finds the maximum score for each token and subtracts it to
    prevent overflow. Here a softcap already limits every raw class score
    $s_i$. For positive $a$ and $0<b\le64$, even the sum over all $V$ classes
    has a known upper bound.

    $$
    f(s)=b\tanh(s/a),\qquad
    \sum_{i=1}^V e^{f(s_i)}\le V e^b .
    $$

    That bound fits in float32 for any vocabulary whose size fits in a signed
    32-bit integer. This FlexTape can therefore sum the exponentials directly
    without finding the maximum. The loss can round differently, especially
    when one class is much more likely than the others.

    References:
        [Gemma 2](https://arxiv.org/abs/2408.00118) describes the softcap.
        The bound of 64 is a condition of this float32 implementation.
    """

    shift = "bounded"


class TransformTarget(TransformedProjection):
    r"""Read the target score before applying the pointwise transformation.

    Cross-entropy needs the score of the target class $t$ as well as a sum
    over all classes. Usually both calculations read the transformed scores.
    Because $f$ acts on each entry of the raw scores $s$ independently,
    selecting the target and applying $f$ can happen in either order.

    $$
    [f(s)]_t=f(s_t).
    $$

    This FlexTape looks up the raw target score and transforms it separately.
    The lookup no longer depends on the full transformed array, at the cost of
    evaluating $f$ one extra time per token.

    References:
        theseus.model.unembed.scan_rows gathers the target after
        transforming the entire score group.
    """

    gather = True


class ReplayTransform(TransformedProjection):
    r"""Recompute transformed scores when differentiating the loss.

    The loss $\ell$ and its gradient both use the transformed scores $f(s_i)$,
    where $s_i$ is the raw score for class $i$. JAX can keep all those values
    in memory while computing the logarithm $L$ of the softmax denominator.
    For target $t$, the gradient also needs the derivative of $f$.

    $$
    L=\log\sum_j e^{f(s_j)},\qquad
    \frac{\partial\ell}{\partial s_i}
    =f'(s_i)\left(e^{f(s_i)-L}-\mathbf{1}_{i=t}\right).
    $$

    This FlexTape keeps the raw scores and computes $f$ again for the
    gradient. JAX can release the first set of transformed scores earlier. The
    extra arithmetic may cost more than storing and rereading those scores.

    References:
        theseus.model.unembed.scan_rows normally reuses the transformed
        scores and their pullback within a token group.
    """

    replay = True


class CapTargetAndMaximum(CapMaximum):
    r"""Read both the maximum and the selected target before the softcap.

    Cross-entropy reads the target score and finds the largest score to keep
    exponentials from overflowing. Both operations usually read the full array
    of capped scores. With positive scales $a$ and $b$, the cap $f$ preserves
    the order of the raw scores $s_i$.

    $$
    f(s)=b\tanh(s/a),\qquad m=f\!\left(\max_i s_i\right),\qquad
    \ell=m+\log\sum_i e^{f(s_i)-m}-f(s_t).
    $$

    This FlexTape reads the raw score for target $t$ and finds the largest
    raw score. It can cap both values independently of the full array of
    capped scores. The sum still applies the cap to every class.

    References:
        [Gemma 2](https://arxiv.org/abs/2408.00118) uses the equal-scale
        softcap. This rule moves both the target lookup and the maximum.
    """

    gather = True


class GroupScores(TransformedProjection):
    r"""Transform up to 1024 token rows at once and keep the original sum order.

    Small groups limit memory use but require more trips through the loop.
    This FlexTape computes more token losses at once. For token $r$, the loss
    uses the transformed class scores $z_{ri}$ and target $t_r$. The running
    mean $S$ still adds the labeled tokens in smaller groups $B_k$.

    $$
    \ell_r=\log\sum_i e^{z_{ri}}-z_{r,t_r},\qquad
    S_{k+1}=S_k+\frac{1}{N}\sum_{r\in B_k}\ell_r .
    $$

    The sum starts at zero. The divisor $N$ counts all labeled tokens, or
    defaults to one if there are none. Keeping the smaller sums limits changes
    in rounding. The larger score arrays can increase peak memory.

    References:
        theseus.model.unembed.scan_rows supplies the original grouping
        for transformed losses.
    """

    loss_rows = 1024


class ReplayGroup(GroupScores):
    r"""Recompute the transformed scores for each enlarged group.

    Processing up to 1024 tokens together reduces loop overhead but can leave
    more transformed scores in memory. For a token with target $t$, the
    gradient of the loss $\ell$ needs the probability $p_i$ and the derivative
    of the transform $f$ at each raw score $s_i$.

    $$
    p_i=\frac{e^{f(s_i)}}{\sum_j e^{f(s_j)}},\qquad
    \frac{\partial\ell}{\partial s_i}
    =f'(s_i)(p_i-\mathbf{1}_{i=t}) .
    $$

    This FlexTape adds the losses in the usual smaller groups. It evaluates
    $f$ again across the larger group when computing gradients. The extra work
    lets JAX discard the first set of transformed scores earlier.

    References:
        theseus.model.unembed.scan_rows computes the loss and derivative
        together for a smaller group of transformed rows.
    """

    replay = True


class ReplayCappedProjection(CapTargetAndMaximum):
    r"""Process one projection at a time and replay the cap for its gradient.

    The projection computes scores for many tokens together, but the loss
    usually processes them in smaller groups. This FlexTape handles a whole
    projection at once. For each token it finds the largest raw score and the
    raw score for target $t$ among the scores $s_i$. Positive scales $a,b$ let
    it cap the maximum after finding it.

    $$
    f(s)=b\tanh(s/a),\qquad m=f(\max_i s_i),\qquad
    \ell=\log\sum_i e^{f(s_i)-m}+m-f(s_t).
    $$

    The loss subtracts the capped maximum $m$ to keep exponentials from
    overflowing. This FlexTape recomputes the cap for the gradient so it can
    discard the first set of capped scores earlier. Processing more tokens
    together saves loop iterations but can increase peak memory.

    References:
        [Gemma 2](https://arxiv.org/abs/2408.00118) describes the
        equal-scale transformation. Grouping and replay are local choices.
    """

    loss_rows = NUM_TOKENS_PER_PROJECTION_CHUNK
    replay = True


class ReplayBoundedProjection(ReplayCappedProjection):
    r"""Process a whole projection without subtracting the maximum.

    The usual loss finds the largest score for each token to avoid overflow.
    For raw scores $s_i$, a cap with $a>0$ and $0<b\le64$ already keeps the
    sum of exponentials within float32 range for vocabularies indexed by
    signed 32-bit integers. This FlexTape can skip that search.

    $$
    f(s)=b\tanh(s/a),\qquad
    \ell=\log\sum_i e^{f(s_i)}-f(s_t).
    $$

    It reads the raw score for target $t$ separately and processes all tokens
    in a projection together. It recomputes the cap for the gradient. This
    saves loop iterations but can increase peak memory, and skipping the
    maximum can change rounding.

    References:
        [Gemma 2](https://arxiv.org/abs/2408.00118) describes the
        equal-scale softcap. The range check and replay are local choices.
    """

    shift = "bounded"
