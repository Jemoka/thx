"""Choose when to multiply the vocabulary score gradients by features and weights.

These rules apply to the plain tiled loss after ChunkedUnembed. Keeping all
score gradients until backpropagation can cost more memory than retaining
weight gradients. Moving the loss scale or combining tiles can change rounding.
"""

from collections.abc import Iterable, Mapping
from functools import partial
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
from jax.custom_derivatives import CustomVJPPrimal, SymbolicZero
from jax.extend import core

from theseus.model.flextape import FlexTape
from theseus.model.unembed import (
    NUM_TOKENS_PER_LOSS_CHUNK,
    NUM_TOKENS_PER_PROJECTION_CHUNK,
    bwd,
    cross_entropy_from_residuals,
    scan_rows,
)

Array = jax.Array
Pair = tuple[Array, Array]
Saved = tuple[Array, Array, Array, Array | None]


class DelayProducts(FlexTape):
    r"""Delay both vocabulary gradients until the backward pass.

    The model multiplies token features $X$ by the transpose of the
    vocabulary weights $W$. The resulting matrix $Z$ has one row per
    token and one column per vocabulary entry. While computing the
    mean cross-entropy $L$, theseus also computes its gradient $D$ with
    respect to the scores. Ignored tokens contribute zero gradient.

    $$
    Z = XW^\top,\qquad D = \nabla_Z L,\qquad
    \nabla_X L = DW,\qquad \nabla_W L = D^\top X.
    $$

    Normally, theseus computes the gradients for $X$ and $W$ as soon
    as $D$ is ready and saves both. This FlexTape saves $D$ instead.
    The compiler can schedule both multiplications during the backward
    pass. Keeping $D$ can cost more memory than saving the two gradients.
    The rule applies when the projection fits in one group of tokens and
    the loss uses the scores directly.

    References:
        ``theseus.model.unembed.fwd`` normally computes both products
        while the projection chunk is available.
        [Megatron Core](https://docs.nvidia.com/megatron-core/developer-guide/0.20.1/apidocs/core/core.tensor_parallel.layers.html)
        retains final-layer inputs and output gradients to defer the
        weight gradient. Here the input gradient also waits.
    """

    NICE = 1
    mode: ClassVar[str] = "delay"
    multiple_chunks: ClassVar[bool] = False

    @staticmethod
    def _weight_gradient(dz: Array, x: Array) -> Array:
        """Accumulate one gradient per vocabulary row over all tokens."""
        return jnp.einsum("...v,...d->vd", dz, x)

    @staticmethod
    @partial(jax.custom_vjp, nondiff_argnums=(3,))
    def _project(x: Array, w: Array, targets: Array, mode: str) -> Pair:
        """Keep the standard projection for inference."""
        return cross_entropy_from_residuals(x, w, targets)

    @staticmethod
    def _forward(x: Array, w: Array, targets: Array, mode: str) -> tuple[Pair, Saved]:
        """Optionally split the projection and retain the gradients needed for backpropagation."""
        if isinstance(x, CustomVJPPrimal):
            x, w, targets = jax.tree.map(lambda p: p.value, (x, w, targets))
        batch = targets.shape[0] if targets.ndim > 1 else 1
        rows = x.reshape(batch, -1, x.shape[-1])
        labels = targets.reshape(batch, -1)
        size = max(1, NUM_TOKENS_PER_LOSS_CHUNK // batch)
        width = (
            max(1, NUM_TOKENS_PER_PROJECTION_CHUNK // batch)
            if mode == "unroll"
            else labels.shape[1]
        )
        scale = 1.0 / jnp.maximum(1, (targets != -1).sum()).astype(jnp.float32)
        total = jnp.zeros(batch, jnp.float32)
        logits = []
        gradients = []
        dw = None
        for start in range(0, labels.shape[1], width):
            h = rows[:, start : start + width]
            t = labels[:, start : start + width]
            z = jax.lax.optimization_barrier(h @ w.T)  # type: ignore[no-untyped-call]
            total, dz = scan_rows(total, z, t, scale, training=True, chunk_size=size)
            logits.append(z)
            if mode == "unroll":
                part = DelayProducts._weight_gradient(dz, h)
                dw = part if dw is None else dw + part
                gradients.append(dz @ w)
            else:
                gradients.append(dz)
        scores = jnp.concatenate(logits, axis=1).reshape(*targets.shape, w.shape[0])
        grad = jnp.concatenate(gradients, axis=1)
        if mode == "unroll":
            assert dw is not None
            return (scores, total.sum()), (x, w, dw, grad.reshape(x.shape))
        dz = grad.reshape(scores.shape)
        dx = dz @ w if mode == "features" else None
        return (scores, total.sum()), (x, w, dz, dx)

    @staticmethod
    def _backward(
        mode: str,
        saved: Saved,
        seeds: tuple[Array | SymbolicZero, Array | SymbolicZero],
    ) -> tuple[Array, Array, None]:
        """Use the ordinary derivative whenever both scores and loss contribute."""
        x, w, grad, dx = saved
        logits, loss = seeds
        if isinstance(loss, SymbolicZero):
            assert not isinstance(logits, SymbolicZero)
            return logits @ w, DelayProducts._weight_gradient(logits, x), None
        if isinstance(logits, SymbolicZero):
            scale = loss.astype(grad.dtype)
            if mode == "scores":
                dz = grad * scale
                return dz @ w, DelayProducts._weight_gradient(dz, x), None
            if mode == "features":
                assert dx is not None
                return dx * scale, DelayProducts._weight_gradient(grad, x * scale), None
        if dx is None:
            dx = grad @ w
        dw = grad if mode == "unroll" else DelayProducts._weight_gradient(grad, x)
        return bwd(None, None, (x, w, dx, dw), seeds)

    @classmethod
    def equal(cls, a: Any, b: Any) -> bool:
        """Compare integer settings from separate traces of the loss scan.

        Args:
            a: A parameter value from the vocabulary loss pattern.
            b: The corresponding value from the model.

        Returns:
            True for typed integers with the same JAX type and value.
            Other settings follow the usual FlexTape comparison.
        """
        if type(a) is type(b) and isinstance(a, int) and hasattr(a, "aval"):
            return bool(a.aval == b.aval and int(a) == int(b))
        return super().equal(a, b)

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Try only calls with the three operands of a vocabulary loss.

        Args:
            producers: Maps each result to its operation.

        Yields:
            Features, weights and labels with the expected number of chunks.
        """
        for eq in producers.values():
            if (
                eq.primitive is not core.primitives.custom_vjp_call_p
                or len(eq.invars) != 3
            ):
                continue
            x, w, t = (v.aval for v in eq.invars)
            if (
                not isinstance(t, jax.core.ShapedArray)
                or not isinstance(x, jax.core.ShapedArray)
                or not isinstance(w, jax.core.ShapedArray)
                or not t.size
                or not x.ndim
                or w.ndim != 2
                or x.dtype != w.dtype
                or x.shape[-1] != w.shape[-1]
                or x.shape[:-1] != t.shape
                or not jnp.issubdtype(t.dtype, jnp.integer)
            ):
                continue
            batch = t.shape[0] if t.ndim > 1 else 1
            multiple = t.size // batch > max(
                1, NUM_TOKENS_PER_PROJECTION_CHUNK // batch
            )
            if multiple == cls.multiple_chunks:
                yield x, w, t

    @staticmethod
    def match(x: Array, w: Array, targets: Array) -> Pair:
        """Find the plain tiled vocabulary projection and its loss.

        Args:
            x: One feature vector per token.
            w: One weight vector per vocabulary entry.
            targets: Vocabulary indices, with -1 for ignored tokens.

        Returns:
            Raw scores and the mean loss over valid tokens.
        """
        return cross_entropy_from_residuals(x, w, targets)

    @classmethod
    def run(cls, x: Array, w: Array, targets: Array) -> Pair:
        """Change when the training step computes the two matrix gradients.

        Args:
            x: One feature vector per token.
            w: One weight vector per vocabulary entry.
            targets: Vocabulary indices, with -1 for ignored tokens.

        Returns:
            Raw scores and the mean loss over valid tokens.
        """
        return DelayProducts._project(x, w, targets, cls.mode)


DelayProducts._project.defvjp(
    DelayProducts._forward, DelayProducts._backward, symbolic_zeros=True
)


class ScaleScores(DelayProducts):
    r"""Apply the incoming loss multiplier once to vocabulary score gradients.

    The model uses token features $X$ and vocabulary weights $W$ to
    compute scores $Z$. Here $D$ is the gradient of mean cross-entropy
    with respect to $Z$. If the training objective $L$ scales that loss
    by $g$, the backward pass normally multiplies both the feature and
    weight gradients by $g$.

    $$
    Z = XW^\top,\qquad S = gD,\qquad
    \nabla_X L = SW = g(DW),\qquad
    \nabla_W L = S^\top X = g(D^\top X).
    $$

    This FlexTape scales $D$ once to get $S$. Both matrix products then
    include the scale. This saves multiplications when $D$ has fewer
    entries than the two gradients combined. Scaling earlier can change
    rounding or turn small values into zeros. If another part of the
    objective also uses the scores, the rule keeps the usual order.

    References:
        ``theseus.model.unembed.bwd`` normally applies the incoming loss
        multiplier to each of the two gradients after the products.
    """

    mode = "scores"


class ScaleFeatures(DelayProducts):
    r"""Scale the token features before computing the vocabulary gradient.

    The model uses token features $X$ and vocabulary weights $W$ to
    compute scores $Z$. Here $D$ is the gradient of mean cross-entropy
    with respect to $Z$. If the training objective $L$ scales that loss
    by $g$, theseus normally applies $g$ to the completed weight gradient.
    That means scaling one row for every vocabulary entry.

    $$
    Z = XW^\top,\qquad
    \nabla_W L = D^\top(gX) = g(D^\top X),\qquad
    \nabla_X L = g(DW).
    $$

    This FlexTape applies $g$ to $X$ before computing the weight gradient.
    It scales one row per token, which saves work when there are fewer
    tokens than vocabulary entries. The feature gradient still gets its
    scale after the multiplication. Moving the scale can change rounding.
    If another part of the objective also uses the scores, the rule keeps
    the usual order for both gradients.

    References:
        ``theseus.model.unembed.bwd`` scales the completed gradients.
        [Zero Bubble Pipeline Parallelism](https://arxiv.org/abs/2401.10241)
        describes scheduling input and weight gradients separately. Here
        only the weight product waits for the incoming loss multiplier.
    """

    mode = "features"


class JoinChunks(DelayProducts):
    r"""Combine multiple vocabulary projections into one.

    To limit memory use, theseus normally projects one group of token
    rows $X_k$ at a time using the vocabulary weights $W$. Each group
    produces a partial weight gradient. The model adds these matrices
    to get the gradient of the mean loss $L$ over all valid tokens.

    $$
    Z = XW^\top,\qquad D = \nabla_Z L,\qquad
    \nabla_X L = DW,\qquad
    \nabla_W L = D^\top X = \sum_k D_k^\top X_k.
    $$

    This FlexTape projects all rows of $X$ at once to get scores $Z$.
    It still computes the loss in small groups but saves all the score
    gradients $D$ for the backward pass. A single multiplication now
    combines every group's contribution to the weight gradient. This
    can change rounding and requires enough memory to hold the full
    array of score gradients.

    References:
        ``theseus.model.unembed.fwd`` normally projects separate groups
        and accumulates a partial weight gradient from each group.
    """

    multiple_chunks = True


class UnrollChunks(JoinChunks):
    r"""Spell out the vocabulary products for each group of tokens.

    The vocabulary projection normally runs two loops. The outer loop
    uses the vocabulary weights $W$ to turn each group of token rows
    $X_k$ into scores $Z_k$. The inner loop handles smaller
    groups of scores to compute the mean loss $L$ over valid tokens
    and its gradient $D_k$ for that group.

    $$
    Z_k = X_k W^\top,\qquad D_k = \nabla_{Z_k} L,\qquad
    \nabla_{X_k} L = D_k W,\qquad
    \nabla_W L = \sum_k D_k^\top X_k.
    $$

    This FlexTape writes each group's products into the program that
    JAX compiles. The compiler can then schedule work across groups
    without running the outer loop. The inner loop stays in place.
    The rule joins the input gradients in token order and adds the
    weight gradients, even if the last group is shorter. More groups
    can increase compilation time and peak memory.

    References:
        ``theseus.model.unembed.fwd`` scans projection groups.
        ``theseus.model.unembed.scan_rows`` handles the smaller groups
        of scores used to compute the loss.
    """

    mode = "unroll"
