"""Reuse the bias gradient when differentiating a scaled and shifted projection."""

from collections.abc import Iterable, Mapping
from functools import partial
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
from jax.extend import core

from theseus.model.flextape import FlexTape

Array = jax.Array
Saved = tuple[Array, Array, Array, Array]


class ShiftFromBias(FlexTape):
    r"""Recover the input shift gradient from the output bias gradient.

    A dense layer can follow a learned scale $s$ and shift $t$. Each row
    of $X$ contains the features of one token $n$. The weight matrix $W$
    mixes input features $i$ into output features $j$, and the bias $b$
    adds an offset to each output.

    $$
    Y_{nj} = \sum_i (s_i X_{ni} + t_i)W_{ij} + b_j.
    $$

    The backward pass receives $G$, the gradient of the loss $L$ with
    respect to the output $Y$. JAX sums $G$ over tokens to find the bias
    gradient. It normally sums over the tokens again after multiplying
    by the weights to find the shift gradient.

    $$
    \frac{\partial L}{\partial b_j} = \sum_n G_{nj},
    \qquad
    \frac{\partial L}{\partial t_i}
    = \sum_n \sum_j G_{nj} W_{ij}
    = \sum_j W_{ij} \frac{\partial L}{\partial b_j}.
    $$

    This FlexTape multiplies the bias gradient by $W$ to get the shift
    gradient. This replaces the second sum over all tokens with a
    matrix-vector product. Changing the order can change rounding. The
    custom backward pass supports reverse-mode differentiation only.

    References:
        ``theseus.model.layers.layernorm.LayerNorm`` applies the learned
        scale and shift when its bias is enabled.
        [jax.custom_vjp](https://docs.jax.dev/en/latest/_autosummary/jax.custom_vjp.html)
        documents the restriction on forward-mode differentiation.
    """

    reuse_weight: ClassVar[bool] = False

    @staticmethod
    def _expand(x: Array, scale: Array, shift: Array, w: Array, bias: Array) -> Array:
        """Apply the feature scale and shift before a biased dense layer."""
        z = jax.lax.dot_general(scale * x + shift, w, (((x.ndim - 1,), (0,)), ((), ())))
        return z + bias.reshape((1,) * (x.ndim - 1) + (bias.size,))

    @staticmethod
    @partial(jax.custom_vjp, nondiff_argnums=(5,))
    def _project(
        x: Array, scale: Array, shift: Array, w: Array, bias: Array, reuse_weight: bool
    ) -> Array:
        """Keep the forward computation unchanged."""
        return ShiftFromBias._expand(x, scale, shift, w, bias)

    @staticmethod
    def _forward(
        x: Array, scale: Array, shift: Array, w: Array, bias: Array, reuse_weight: bool
    ) -> tuple[Array, Saved]:
        """Keep the unscaled input for use in the weight gradient."""
        return ShiftFromBias._expand(x, scale, shift, w, bias), (x, scale, shift, w)

    @staticmethod
    def _backward(reuse_weight: bool, saved: Saved, dy: Array) -> tuple[Array, ...]:
        """Sum the rows before multiplying by the weights to recover the shift gradient."""
        x, scale, shift, w = saved
        axes = tuple(range(x.ndim - 1))
        db = jax.lax.reduce_sum(dy, axes)
        da = dy @ w.T
        if reuse_weight:
            # The gradient of the combined weight is x.T @ dy. Its row-wise
            # product with w gives the scale gradient after summation.
            dtype = jnp.promote_types(w.dtype, jnp.float32)
            product = jnp.einsum("...i,...j->ij", x, dy, preferred_element_type=dtype)
            ds = (product * w.astype(dtype)).sum(axis=1).astype(scale.dtype)
            dw = (
                product * scale[:, None] + shift.astype(dtype)[:, None] * db[None, :]
            ).astype(w.dtype)
        else:
            ds = jax.lax.reduce_sum(da * x, axes)
            dw = jnp.einsum("...i,...j->ij", scale * x + shift, dy)
        return da * scale, ds, w @ db, dw, db

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Infer parameter shapes from each projection instead of trying every combination.

        Args:
            producers: Maps each result to the operation that produced it.

        Yields:
            Input, scale, shift, weight and bias descriptions.
        """
        for eq in producers.values():
            if eq.primitive is jax.lax.dot_general_p:
                x, w = (v.aval for v in eq.invars)
                if (
                    isinstance(x, jax.core.ShapedArray)
                    and isinstance(w, jax.core.ShapedArray)
                    and x.ndim
                    and w.ndim == 2
                    and x.shape[-1] == w.shape[0]
                    and x.dtype == w.dtype
                ):
                    scale = jax.core.ShapedArray((w.shape[0],), x.dtype)
                    bias = jax.core.ShapedArray((w.shape[1],), x.dtype)
                    yield x, scale, scale, w, bias

    @staticmethod
    def match(x: Array, scale: Array, shift: Array, w: Array, bias: Array) -> Array:
        """Find a dense layer following a learned scale and shift.

        Args:
            x: Input features.
            scale: Multiplier per input feature.
            shift: Offset per input feature.
            w: Projection matrix.
            bias: Offset per output feature.

        Returns:
            The projected features including the output bias.
        """
        return ShiftFromBias._expand(x, scale, shift, w, bias)

    @classmethod
    def run(cls, x: Array, scale: Array, shift: Array, w: Array, bias: Array) -> Array:
        """Reuse gradients of the dense layer for the preceding operation.

        Args:
            x: Input features.
            scale: Multiplier per input feature.
            shift: Offset per input feature.
            w: Projection matrix.
            bias: Offset per output feature.

        Returns:
            The same projected features with a different backward pass.
        """
        return ShiftFromBias._project(x, scale, shift, w, bias, cls.reuse_weight)


ShiftFromBias._project.defvjp(ShiftFromBias._forward, ShiftFromBias._backward)


class ScaleFromWeight(ShiftFromBias):
    r"""Compute the scale gradient from a single matrix of row products.

    Each row of $X$ contains the features of one token $n$. The model
    scales each input feature $i$ by $s_i$ and shifts it by $t_i$.
    The dense layer then uses weights $W$ and bias $b$ to produce
    output features $j$. The backward pass receives $G$, the gradient
    of the loss $L$ with respect to the output $Y$.

    $$
    Y_{nj} = \sum_i(s_i X_{ni}+t_i) W_{ij}+b_j,
    \qquad P = X^\top G,\qquad q_j = \sum_n G_{nj}.
    $$

    JAX would normally use the scaled and shifted features to compute
    the weight gradient, then sum over tokens separately for the scale
    gradient. This FlexTape multiplies the original features by the output
    gradients to form $P$. Each entry of $P$ already sums over all tokens.
    The bias gradient $q$ supplies the remaining contribution from the shift.

    $$
    \begin{aligned}
    \frac{\partial L}{\partial s_i} &= \sum_j P_{ij}W_{ij},\\
    \frac{\partial L}{\partial W_{ij}} &= s_i P_{ij} + t_i q_j,\\
    \nabla_t L &= Wq.
    \end{aligned}
    $$

    The scale gradient now sums over output features. The shift gradient
    also reuses $q$. Keeping $P$ in at least float32 can cost extra memory,
    and the sums can round differently. The custom backward pass supports
    reverse-mode differentiation only.

    References:
        ``theseus.model.layers.layernorm.LayerNorm`` supplies the scale
        and shift for the projection when its bias is enabled.
    """

    reuse_weight = True
