"""Differentiate a shared expert whose output has one learned weight per row."""

from collections.abc import Iterable, Mapping
from math import gcd
from typing import Any

import jax
import jax.numpy as jnp
from jax.extend import core

from theseus.model.flextape import FlexTape

Pair = tuple[jax.Array, jax.Array]
Triple = tuple[jax.Array, jax.Array, jax.Array]


class LearnedScale(FlexTape):
    r"""Keep one FP32 sigmoid per row to recover its value and slope.

    The shared expert processes every token. A single score $z$ determines
    how much of its output row $h$ to keep. The sigmoid turns $z$ into a
    weight $s$ between zero and one. Each feature $j$ in the weighted row
    $y$ uses the same $s$. Bars denote loss gradients.

    $$
    s = \sigma(z), \qquad y_j = s h_j, \qquad
    \bar h_j = s\bar y_j, \qquad
    \bar z = \left(\sum_j \bar y_j h_j\right)s(1-s)
    $$

    JAX can save both the weight and its slope for the backward pass. This
    rule saves one 32-bit weight per token alongside $h$. It converts the
    weight to the feature type to scale the row, then recovers the slope
    $s(1-s)$ in 32-bit precision when computing the gradient of $z$. The
    rule supports reverse mode only.

    References:
        ``theseus.model.moe.shared.SharedGatedMoE.__call__`` computes
        the shared expert's sigmoid weight and scales the output row.
    """

    @staticmethod
    def _products(
        producers: Mapping[core.Var, core.JaxprEqn],
    ) -> Iterable[tuple[Any, Any]]:
        """Find rows multiplied by a scalar on their last axis."""
        for eq in producers.values():
            if eq.primitive.name != "mul":
                continue
            gate, row = eq.invars
            a, b = gate.aval, row.aval
            if (
                isinstance(a, jax.core.ShapedArray)
                and isinstance(b, jax.core.ShapedArray)
                and b.ndim
                and a.shape == (*b.shape[:-1], 1)
                and a.dtype == b.dtype
                and jnp.issubdtype(b.dtype, jnp.floating)
            ):
                yield a, row

    @staticmethod
    def _logit_gradient(ds: jax.Array, s: jax.Array) -> jax.Array:
        """Apply the sigmoid slope in the precision used by the original gate."""
        return (ds.astype(s.dtype) * (s * (1 - s))).astype(ds.dtype)

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Find multiplications that reduce one gate gradient per row.

        Args:
            producers: Operations that produced the values in the function.

        Returns:
            Compatible scalar and row shapes.
        """
        return ((gate, row.aval) for gate, row in LearnedScale._products(producers))

    @staticmethod
    def match(logits: jax.Array, shared: jax.Array) -> jax.Array:
        """Find the learned sigmoid multiplying the shared expert.

        Args:
            logits: One unnormalized weight per row, with a final axis of size one.
            shared: The expert's output rows.

        Returns:
            Each row scaled by its sigmoid weight.
        """
        return jax.nn.sigmoid(logits.astype(jnp.float32)).astype(shared.dtype) * shared

    @staticmethod
    @jax.custom_vjp
    def run(logits: jax.Array, shared: jax.Array) -> jax.Array:
        """Weight the rows and retain the sigmoid for backpropagation.

        Args:
            logits: Input to the sigmoid.
            shared: The expert's output rows.

        Returns:
            The scaled rows.
        """
        return LearnedScale.match(logits, shared)

    @staticmethod
    def _forward(logits: jax.Array, shared: jax.Array) -> tuple[jax.Array, Pair]:
        """Keep the sigmoid before casting to the output dtype."""
        s = jax.nn.sigmoid(logits.astype(jnp.float32))
        return s.astype(shared.dtype) * shared, (s, shared)

    @staticmethod
    def _backward(saved: Pair, grad: jax.Array) -> Pair:
        """Sum each row's contributions to its scalar weight."""
        s, shared = saved
        ds = jax.lax.reduce_sum(grad * shared, (grad.ndim - 1,))[..., None]
        return LearnedScale._logit_gradient(ds, s), s.astype(shared.dtype) * grad


LearnedScale.run.defvjp(LearnedScale._forward, LearnedScale._backward)


class DotScaleDown(FlexTape):
    r"""Recompute the shared projection for a rowwise dot product.

    The shared expert multiplies each token's hidden features $h$ by a
    matrix $W$. A sigmoid weight $s$ scales the resulting row $p$ to produce
    $y$. The backward pass needs $p$ to compute the gradient of $s$. Bars
    denote loss gradients.

    $$
    p = h W, \qquad y = s p, \qquad
    \bar s = \langle \bar y, p \rangle
    $$

    JAX already needs $h$ and $W$ to differentiate the matrix product. This
    rule saves those inputs and $s$, then repeats the matrix product during
    the backward pass to avoid storing $p$. It computes one dot product per
    token in a single batch. This can round differently from summing BF16
    products. The rule supports reverse mode only.

    References:
        ``theseus.model.moe.shared.SharedGatedMoE.__call__`` applies the
        sigmoid after the shared expert's output projection.
    """

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Look for a matrix product feeding the learned gate.

        Args:
            producers: Operations that produced the values in the function.

        Yields:
            The scalar weight, hidden features and projection matrix types.
        """
        for gate, row in LearnedScale._products(producers):
            eq = producers.get(row)
            if eq is None or eq.primitive.name != "dot_general":
                continue
            h, w = eq.invars
            if (
                isinstance(w.aval, jax.core.ShapedArray)
                and isinstance(h.aval, jax.core.ShapedArray)
                and w.aval.ndim == 2
                and h.aval.dtype == w.aval.dtype == gate.dtype
            ):
                yield gate, h.aval, w.aval

    @staticmethod
    def match(logits: jax.Array, h: jax.Array, w: jax.Array) -> jax.Array:
        """Find an expert projection followed by a learned sigmoid weight.

        Args:
            logits: One sigmoid input per row.
            h: Hidden features before the projection.
            w: The output matrix.

        Returns:
            The weighted projection.
        """
        return LearnedScale.match(logits, h @ w)

    @staticmethod
    @jax.custom_vjp
    def run(logits: jax.Array, h: jax.Array, w: jax.Array) -> jax.Array:
        """Use a batched dot to differentiate the scalar gate.

        Args:
            logits: One sigmoid input per row.
            h: Hidden features.
            w: The output matrix.

        Returns:
            The weighted projection.
        """
        return DotScaleDown.match(logits, h, w)

    @staticmethod
    def _forward(
        logits: jax.Array, h: jax.Array, w: jax.Array
    ) -> tuple[jax.Array, Triple]:
        """Retain the projection inputs and one sigmoid value per row."""
        y, (s, _) = LearnedScale._forward(logits, h @ w)
        return y, (s, h, w)

    @staticmethod
    def _row_gradient(grad: jax.Array, shared: jax.Array) -> jax.Array:
        """Contract the output features, leaving one derivative per token."""
        axes = tuple(range(grad.ndim - 1))
        last = (grad.ndim - 1,)
        return jax.lax.dot_general(grad, shared, ((last, last), (axes, axes)))[
            ..., None
        ]

    @classmethod
    def _backward(cls, saved: Triple, grad: jax.Array) -> Triple:
        """Recover the scalar derivative and both projection gradients."""
        s, h, w = saved
        ds = cls._row_gradient(grad, h @ w)
        dy = grad * s.astype(grad.dtype)
        rows = tuple(range(grad.ndim - 1))
        dw = jax.lax.dot_general(h, dy, ((rows, rows), ((), ())))
        return LearnedScale._logit_gradient(ds, s), dy @ w.T, dw


DotScaleDown.run.defvjp(DotScaleDown._forward, DotScaleDown._backward)


class TiledScaleDown(DotScaleDown):
    r"""Sum products in FP32 groups instead of using a batched dot.

    The shared expert projects a token's hidden features $h$ through a
    matrix $W$. One sigmoid weight $s$ scales all $F$ features of the
    projected row $p$ to produce $y$. Computing the gradient of $s$ requires
    summing one product per feature.

    This rule splits the row into $K$ equal groups of $B$ adjacent features
    so that JAX can sum the groups independently. Bars denote loss
    gradients.

    $$
    p = h W, \qquad y = s p, \qquad K = \gcd(32,F), \qquad B = F/K
    $$

    $$
    q_k = \sum_{j=kB}^{(k+1)B-1} \bar y_j p_j, \qquad
    \bar s = \sum_{k=0}^{K-1} q_k
    $$

    The backward pass repeats the projection to avoid storing $p$. It
    multiplies each pair of features in their original type, then uses
    32-bit floats for both the group sums $q_k$ and the final sum. Grouping
    the additions can change rounding. The rule supports reverse mode only.

    References:
        ``theseus.model.moe.shared.SharedGatedMoE.__call__`` supplies the
        weighted projection whose derivative is grouped here.
    """

    @staticmethod
    @jax.custom_vjp
    def run(logits: jax.Array, h: jax.Array, w: jax.Array) -> jax.Array:
        """Accumulate the gate derivative in up to 32 groups per row.

        Args:
            logits: One sigmoid input per row.
            h: Hidden features.
            w: The output matrix.

        Returns:
            The weighted projection.
        """
        return DotScaleDown.match(logits, h, w)

    @staticmethod
    def _row_gradient(grad: jax.Array, shared: jax.Array) -> jax.Array:
        """Sum equal groups first, then reduce their partial sums in FP32."""
        width = grad.shape[-1]
        groups = gcd(32, width)
        pieces = (grad * shared).reshape(*grad.shape[:-1], groups, width // groups)
        partials = pieces.sum(-1, dtype=jnp.float32)
        return partials.sum(-1, keepdims=True).astype(grad.dtype)


TiledScaleDown.run.defvjp(TiledScaleDown._forward, TiledScaleDown._backward)
