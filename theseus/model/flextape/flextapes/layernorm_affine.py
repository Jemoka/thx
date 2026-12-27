"""Choose what to retain for LayerNorm with a learned scale and bias.

The source computes row statistics in float32 and casts the result back
before multiplying by the learned scale. Both rules preserve those casts.
Saving different values can change how XLA rounds preceding operations.
These custom reverse passes do not support jax.jvp.
"""

from collections.abc import Iterable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax.extend import core

from theseus.model.flextape import FlexTape
from .layernorm_shared import LayerNormPattern


class AffinePattern(FlexTape):
    r"""Recognize normalization followed by a learned scale and bias.

    LayerNorm first normalizes each row $x$ in float32. The conversion
    $Q$ rounds the result back to the input's original precision. Each
    feature $i$ has a learned multiplier $w_i$ and offset $b_i$ that
    determine its final value $y_i$.

    $$
    n=Q\left(\frac{x-\operatorname{mean}(x)}
    {\sqrt{\operatorname{var}(x)+10^{-5}}}\right),\qquad
    y_i=w_i n_i+b_i .
    $$

    The backward pass needs the rounded values $n$ again to calculate
    the gradient of $w$. By matching the multiplication as well as the
    normalization, a rule can choose whether to save $n$ or recreate it.

    References:
        ``theseus.model.layers.layernorm.LayerNorm`` defines the original
        float32 normalization and the cast before the learned scale.
    """

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Find scale and bias vectors with one entry per input feature.

        Args:
            producers: Maps JAX results to their producing operations.

        Yields:
            An input array and two vectors of its dtype, one for each
            learned parameter.
        """
        arrays = {
            v.aval
            for eq in producers.values()
            for v in eq.invars
            if isinstance(v, core.Var)
            and isinstance(v.aval, jax.core.ShapedArray)
            and v.aval.ndim
            and jnp.issubdtype(v.aval.dtype, jnp.floating)
        }
        vectors = {(v.shape[0], v.dtype): v for v in arrays if v.ndim == 1}
        for x in arrays:
            vector = vectors.get((x.shape[-1], x.dtype))
            if x.shape[-1] and vector is not None:
                yield x, vector, vector

    @staticmethod
    def match(x: jax.Array, weight: jax.Array, bias: jax.Array) -> jax.Array:
        """Find a learned LayerNorm with float32 row statistics.

        Args:
            x: Rows of features.
            weight: One multiplier per feature.
            bias: One offset per feature.

        Returns:
            The normalized rows multiplied by weight and shifted by bias.
        """
        return weight * AffinePattern._features(x) + bias

    @staticmethod
    def _features(x: jax.Array) -> jax.Array:
        """Round the normalized features before applying the learned scale."""
        return LayerNormPattern.match(x.astype(jnp.float32)).astype(x.dtype)

    @staticmethod
    def _parameters(n: jax.Array, grad: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Sum the scale and bias gradients over every axis except features."""
        axes = tuple(range(n.ndim - 1))
        return jax.lax.reduce_sum(grad * n, axes), jax.lax.reduce_sum(grad, axes)

    @staticmethod
    def _center(x: jax.Array) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        """Save centered rows so the backward pass can recover the values multiplied by weight."""
        f = x.astype(jnp.float32)
        n, mean, scale = LayerNormPattern._normalize(f)
        return n.astype(x.dtype), (f - mean, scale)

    @staticmethod
    def _input_gradient(
        centered: jax.Array, scale: jax.Array, grad: jax.Array
    ) -> jax.Array:
        """Use the saved divisor to compute the gradient of the input features."""
        return LayerNormPattern._pullback(
            centered, scale, 0.5 / scale, jax.lax.integer_pow(scale, -2), grad
        )


class SaveCenter(AffinePattern):
    r"""Recover the normalized values when computing the scale gradient.

    LayerNorm subtracts the mean of row $x_j$ to get $c_j$, then divides
    by $s_j$. The conversion $Q$ rounds the result to the input's original
    precision. The scale $w_i$ and bias $b_i$ apply to feature $i$ in
    every row.

    $$
    \begin{aligned}
    c_j &= x_j-\operatorname{mean}(x_j), &
    s_j &= \sqrt{\operatorname{var}(x_j)+10^{-5}}, \\
    n_j &= Q(c_j/s_j), &
    y_{ji} &= w_i n_{ji}+b_i .
    \end{aligned}
    $$

    The backward pass needs the centered values $c$ for the input gradient
    and the rounded values $n$ for the scale gradient. Each array has as many
    elements as the input. This rule saves $c$ and the divisors $s$ in
    float32. It repeats the division and rounding when it needs $n$.

    Here $g$ is the gradient of the loss $L$ with respect to the output
    $y$. Every row contributes to the gradient of the same scale $w_i$.

    $$
    \frac{\partial L}{\partial w_i}=\sum_j g_{ji}\,Q(c_{ji}/s_j).
    $$

    References:
        [Triton Layer Normalization](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html)
        derives the input, scale and bias gradients.
    """

    @staticmethod
    @jax.custom_vjp
    def run(x: jax.Array, weight: jax.Array, bias: jax.Array) -> jax.Array:
        """Keep the centered values for the input and scale gradients.

        Args:
            x: Rows of features.
            weight: One multiplier per feature.
            bias: One offset per feature.

        Returns:
            Scaled and shifted normalized rows.
        """
        return AffinePattern.match(x, weight, bias)

    @staticmethod
    def _forward(x: jax.Array, weight: jax.Array, bias: jax.Array) -> Any:
        """Save the numerator and divisor without retaining the quotient."""
        n, (c, scale) = AffinePattern._center(x)
        return weight * n + bias, (c, scale, weight)

    @staticmethod
    def _backward(saved: Any, grad: jax.Array) -> Any:
        """Divide and cast again to recover the input to the scale."""
        c, scale, weight = saved
        n = (c / scale).astype(grad.dtype)
        dx = AffinePattern._input_gradient(
            c, scale, (grad * weight).astype(jnp.float32)
        )
        return dx.astype(grad.dtype), *AffinePattern._parameters(n, grad)


SaveCenter.run.defvjp(SaveCenter._forward, SaveCenter._backward)


class SaveCast(AffinePattern):
    r"""Save the rounded normalized values for the scale gradient.

    LayerNorm normalizes each input row $x_j$ in float32 using $f$ below.
    The conversion $Q$ rounds the result back to the input's original precision.
    The scale $w_i$ and bias $b_i$ then act on feature $i$ in every row.

    $$
    f(x_j)=\frac{x_j-\operatorname{mean}(x_j)}
    {\sqrt{\operatorname{var}(x_j)+10^{-5}}},\qquad
    n_j=Q(f(x_j)),\qquad y_{ji}=w_i n_{ji}+b_i .
    $$

    This rule keeps the original input $x$ and the rounded features $n$.
    Given the gradient $g$ of the loss $L$ with respect to the output $y$,
    the backward pass can use $n$ directly to compute the scale gradient.

    $$
    \frac{\partial L}{\partial w_i}=\sum_j g_{ji}\,n_{ji}.
    $$

    For bfloat16 inputs, each saved feature takes two bytes. A centered
    float32 feature would take four. The tradeoff is that the backward
    pass has to recompute the mean and variance from $x$ to find the
    input gradient.

    References:
        ``theseus.model.layers.layernorm.LayerNorm`` defines the original
        float32 normalization and the cast before the learned scale.
    """

    @staticmethod
    @jax.custom_vjp
    def run(x: jax.Array, weight: jax.Array, bias: jax.Array) -> jax.Array:
        """Retain the input and the values used by the learned scale.

        Args:
            x: Rows of features.
            weight: One multiplier per feature.
            bias: One offset per feature.

        Returns:
            Scaled and shifted normalized rows.
        """
        return AffinePattern.match(x, weight, bias)

    @staticmethod
    def _forward(x: jax.Array, weight: jax.Array, bias: jax.Array) -> Any:
        """Save two activation arrays in the original input dtype."""
        n = AffinePattern._features(x)
        return weight * n + bias, (x, n, weight)

    @staticmethod
    def _backward(saved: Any, grad: jax.Array) -> Any:
        """Recompute the input gradient and use the rounded rows for the scale gradient."""
        x, n, weight = saved
        _, back = jax.vjp(LayerNormPattern.match, x.astype(jnp.float32))
        dx = back((grad * weight).astype(jnp.float32))[0]
        return dx.astype(x.dtype), *AffinePattern._parameters(n, grad)


SaveCast.run.defvjp(SaveCast._forward, SaveCast._backward)
