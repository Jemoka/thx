"""Alternative ways to group tokens and align vocabulary matrix products.

The rules share the stock loss calculation. They save the two loss gradients
during training and compute visible logits independently. XLA can drop the
second projection if only the loss is used. Different matrix sizes can change
rounding. As with ChunkedUnembed, the custom derivative requires reverse mode.
"""

from __future__ import annotations

from functools import partial
from typing import ClassVar

import jax
from jax import lax
import jax.numpy as jnp

from theseus.model.axes import Axes, get_local_size_for
from theseus.model.loss import cross_entropy
from theseus.model.unembed import (
    NUM_TOKENS_PER_LOSS_CHUNK,
    NUM_TOKENS_PER_PROJECTION_CHUNK,
    scan_rows,
    unembed,
)
from ..slot import Capture
from .unembed import ChunkedUnembed

A = jax.Array
Pair = tuple[A, A]


class VocabularyProjection(ChunkedUnembed):
    r"""Share one tiled backward pass across vocabulary projection rules.

    During training, JAX can keep a score for every token and vocabulary entry
    until the backward pass. The loss gradient only needs one token's scores
    at a time. For a token with features $x$ and target $t$, each vocabulary
    entry $i$ has weights $w_i$. The loss derivative for each score equals its
    softmax probability, with one subtracted for the target class.

    $$
    z_i=x^\top w_i,\qquad
    \ell=\log\sum_j e^{z_j}-z_t,\qquad
    \frac{\partial\ell}{\partial z_i}=
    \frac{e^{z_i}}{\sum_j e^{z_j}}-\mathbf{1}_{i=t}.
    $$

    This FlexTape computes the feature and weight gradients for each group of
    tokens while their scores are available. It saves the gradients of the
    mean loss over labeled tokens for the backward pass. If the model also
    reads the scores, it may need a second projection.

    References:
        theseus.model.unembed.scan_rows computes each group's loss and
        score gradients in the same buffer.
    """

    NICE = -1
    align: ClassVar[bool] = False
    short_tail: ClassVar[bool] = False
    trim: ClassVar[bool] = False
    original_scores: ClassVar[bool] = False
    original_dw: ClassVar[bool] = False
    precision: ClassVar[lax.Precision | None] = None
    loss_rows: ClassVar[int] = NUM_TOKENS_PER_LOSS_CHUNK

    @staticmethod
    def match(x: A, w: A, targets: A) -> Pair:
        """Find plain cross-entropy after a vocabulary projection.

        Args:
            x: One feature vector per token.
            w: One weight vector per vocabulary entry.
            targets: Class indices, with -1 for ignored tokens.

        Returns:
            The scores and mean loss over labeled tokens.
        """
        scores = x @ w.T
        return scores, cross_entropy(scores, targets)

    @classmethod
    def run(cls, x: A, w: A, targets: A) -> Pair:
        """Keep the scores available and compute loss gradients in chunks.

        Args:
            x: One feature vector per token.
            w: One weight vector per class.
            targets: The correct class for each token, or -1 to skip it.

        Returns:
            Unpadded scores and the mean loss over labeled tokens.
        """
        return x @ w.T, cls._loss(x, w, targets, None)

    @classmethod
    def _loss(cls, x: A, w: A, t: A, transform: Capture | None) -> A:
        """Read the batch sharding before JAX traces the custom derivative."""
        if not t.size:
            scores = x @ w.T
            return cross_entropy(transform(scores) if transform else scores, t)
        batch = t.shape[0] if t.ndim > 1 else 1
        local = get_local_size_for(Axes.BATCH, batch)
        return cls._mean(x, w, t, cls, local, transform)

    @classmethod
    def _project(cls, x: A, w: A) -> A:
        """Compute every vocabulary score for these tokens."""
        return jnp.matmul(x, w.T, precision=cls.precision)

    @classmethod
    def _gradients(cls, x: A, w: A, dz: A) -> Pair:
        """Turn score derivatives into feature and vocabulary derivatives."""
        dx = jnp.matmul(dz, w, precision=cls.precision)
        dw = jnp.einsum("btv,btd->vd", dz, x, precision=cls.precision)
        return dx, dw

    @classmethod
    def _rows(
        cls, total: A, z: A, t: A, scale: A, size: int, transform: Capture | None
    ) -> Pair:
        """Accumulate token losses and overwrite the scores with their gradients."""
        return scan_rows(total, z, t, scale, training=True, chunk_size=size)

    @staticmethod
    @partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5))
    def _mean(
        x: A,
        w: A,
        t: A,
        rule: type[VocabularyProjection],
        local: int,
        transform: Capture | None,
    ) -> A:
        """Use the standard tiled projection when no gradients are needed."""
        _, loss = unembed(x, w, t, score_transform=transform)
        assert loss is not None
        return loss

    @staticmethod
    def _forward(
        x: A,
        w: A,
        t: A,
        rule: type[VocabularyProjection],
        local: int,
        transform: Capture | None,
    ) -> tuple[A, Pair]:
        """Scan equal groups along each sequence and optionally shorten the last group."""
        batch = t.shape[0] if t.ndim > 1 else 1
        rows = x.reshape(batch, -1, x.shape[-1])
        labels = t.reshape(batch, -1)
        length = labels.shape[1]
        width = max(1, NUM_TOKENS_PER_PROJECTION_CHUNK // local)
        size = max(1, rule.loss_rows // local)
        aligned = width - width % size
        if aligned and (length - 1) // aligned == (length - 1) // width:
            width = aligned
        vocab = w.shape[0]
        if rule.align and vocab % 8:
            w = jnp.pad(w, ((0, -vocab % 128), (0, 0)))
        scale = 1.0 / jnp.maximum(1, (t != -1).sum()).astype(jnp.float32)

        def project(state: Pair, inputs: Pair) -> tuple[Pair, A]:
            """Process one group and keep padded classes out of the objective."""
            total, dw = state
            h, y = inputs
            missing = width - y.shape[1] if length > width else 0
            z = (
                rule._project(jnp.pad(h, ((0, 0), (0, missing), (0, 0))), w[:vocab])
                if rule.original_scores
                else rule._project(h, w)
            )
            z = lax.optimization_barrier(z)  # type: ignore[no-untyped-call]
            if rule.trim:
                z = z[:, : y.shape[1], :vocab]
            elif vocab != w.shape[0]:
                z = jnp.where(jnp.arange(w.shape[0]) < vocab, z, -jnp.inf)
            total, dz = rule._rows(total, z, y, scale, size, transform)
            if dz.shape[-1] != w.shape[0]:
                dz = jnp.pad(dz, ((0, 0), (0, 0), (0, w.shape[0] - vocab)))
            if rule.original_dw:
                dx = dz @ w
                original = jnp.pad(dz[..., :vocab], ((0, 0), (0, missing), (0, 0)))
                features = jnp.pad(h, ((0, 0), (0, missing), (0, 0)))
                part = jnp.einsum("btv,btd->vd", original, features)
                part = jnp.pad(part, ((0, w.shape[0] - vocab), (0, 0)))
            else:
                dx, part = rule._gradients(h, w, dz)
            return (total, dw + part), dx

        state = jnp.zeros(batch, jnp.float32), jnp.zeros_like(w)
        if length <= width:
            state, dx = project(state, (rows, labels))
        else:
            pad = 0 if rule.short_tail else -length % width
            rows = jnp.pad(rows, ((0, 0), (0, pad), (0, 0)))
            labels = jnp.pad(labels, ((0, 0), (0, pad)), constant_values=-1)
            stop = labels.shape[1] // width * width
            groups = (
                rows[:, :stop].reshape(batch, -1, width, x.shape[-1]).swapaxes(0, 1),
                labels[:, :stop].reshape(batch, -1, width).swapaxes(0, 1),
            )
            state, dx = lax.scan(project, state, groups)
            dx = dx.swapaxes(0, 1).reshape(batch, stop, x.shape[-1])[:, :length]
            if stop < length:
                state, last = project(state, (rows[:, stop:], labels[:, stop:]))
                dx = jnp.concatenate((dx, last), axis=1)
        total, dw = state
        return total.sum(), (dx.reshape(x.shape), dw[:vocab])

    @staticmethod
    def _backward(
        rule: type[VocabularyProjection],
        local: int,
        transform: Capture | None,
        saved: Pair,
        g: A,
    ) -> tuple[A, A, None]:
        """Scale the saved feature and weight derivatives by the incoming gradient."""
        dx, dw = saved
        return dx * g.astype(dx.dtype), dw * g.astype(dw.dtype), None


VocabularyProjection._mean.defvjp(
    VocabularyProjection._forward, VocabularyProjection._backward
)


class AlignVocabulary(VocabularyProjection):
    r"""Pad the vocabulary to a multiple of 128 rows when needed.

    A vocabulary with $V$ entries gives the projection matrix $V$ rows. GPUs
    can multiply matrices more efficiently when the dimensions divide evenly
    into blocks. If $V$ is not divisible by eight, this FlexTape adds zero
    rows up to the next multiple of 128. Each real entry keeps its score, the
    dot product of token features $x$ and weights $w_i$.

    $$
    V'=128\left\lceil V/128\right\rceil,\qquad
    z_i=\begin{cases}
    x^\top w_i & 0\le i<V,\\
    -\infty & V\le i<V'.
    \end{cases}
    $$

    A zero weight row would give a score of zero and add one to the softmax
    denominator. This FlexTape sets those scores to negative infinity so their
    exponentials vanish. The larger matrix takes extra space and may change
    rounding.

    References:
        [NVIDIA's matrix multiplication guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)
        explains how matrix dimensions affect hardware efficiency.
    """

    align = True


class AlignTail(AlignVocabulary):
    r"""Also skip unused token rows in the last projection.

    For a sequence of $N$ tokens processed in groups of $M$, the last group
    may have only $R$ tokens. The usual projection fills the remaining rows
    with zeros and scores them all. This FlexTape multiplies just the $R$ rows
    of $D$ features by the padded vocabulary weights $W'$.

    $$
    R=N\bmod M,\qquad X_{\rm tail}\in\mathbb R^{R\times D},\qquad
    Z_{\rm tail}=X_{\rm tail}(W')^\top .
    $$

    The loss still ignores the extra vocabulary entries. Skipping the missing
    tokens saves work in both the projection and its gradients. JAX may need
    to compile a separate matrix product for the shorter group.

    References:
        theseus.model.unembed.fwd pads the last group in the original
        projection. This rule changes how that group is processed.
    """

    short_tail = True


class TrimNormalizer(AlignTail):
    r"""Remove padded classes before computing the softmax denominator.

    After padding the vocabulary, a token has $V'$ scores $z$ but only $V$
    real classes. Even a masked column can cost an exponential in the softmax
    calculation. This FlexTape takes just the real columns when computing the
    loss for target $t$.

    $$
    \ell=\log\sum_{i=0}^{V-1} e^{z_i}-z_t,\qquad
    \frac{\partial\ell}{\partial z_i}=0\quad(V\le i<V').
    $$

    The gradient products still use the padded weights. This FlexTape fills
    the missing columns of the score gradient with zeros so the dimensions
    match. Copying the shortened scores or padding the gradient can offset the
    savings.

    References:
        theseus.model.unembed.scan_rows computes the loss on the real
        columns supplied by this rule.
    """

    trim = True


class RestoreProjection(TrimNormalizer):
    r"""Keep the forward matrix size and align only the backward products.

    Changing matrix dimensions can change how a GPU rounds the scores that
    feed the loss. This FlexTape keeps the original projection dimensions. It
    uses only real vocabulary weights $W$ and fills the last group of token
    features $X$ with zero rows to recover the original input $X_0$.

    $$
    X_0=\begin{bmatrix}X\\0\end{bmatrix},\qquad
    Z_0=X_0W^\top,\qquad Z=Z_0[0:\operatorname{rows}(X),:] .
    $$

    The loss uses only the scores for real tokens. Projecting the extra rows
    costs work, but it can keep the scores closer to the original values. Both
    gradient products still use the shorter group and the padded vocabulary.

    References:
        theseus.model.unembed.fwd defines the original projection sizes.
    """

    original_scores = True


class RestoreWeightGradient(TrimNormalizer):
    r"""Keep the original matrix dimensions for the weight gradient.

    The gradient of each vocabulary weight sums contributions from every
    token. Shortening a group can change the order of that sum and its
    rounding. This FlexTape takes the score derivatives $G$ for real classes
    and adds zero rows to both $G$ and the token features $X$ to restore the
    original group size.

    $$
    \nabla_W\ell =
    \begin{bmatrix}G\\0\end{bmatrix}^{\!\top}
    \begin{bmatrix}X\\0\end{bmatrix}=G^\top X .
    $$

    The zero rows add no contribution in exact arithmetic. Processing them
    costs extra work but can reduce rounding differences in the weight
    gradient. The feature gradient still uses the shorter group and padded
    vocabulary.

    References:
        theseus.model.unembed.fwd computes the weight gradient over a
        padded group in the original backward schedule.
    """

    original_dw = True
