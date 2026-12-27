"""Alternative ways to compute the variance in LayerNorm.

All formulas here are equal in real arithmetic. Changing a reduction or
multiplying by a reciprocal can change rounding in the result and gradient.
"""

import jax
import jax.numpy as jnp

from .layernorm_shared import LayerNormPattern


class CenterLayerNorm(LayerNormPattern):
    r"""Use one subtraction for both the numerator and the variance.

    LayerNorm subtracts the mean from each feature in a row $x$.
    JAX's variance calculation also subtracts that mean. This rule
    computes the centered row $c$ once and uses it in both places.
    A bar denotes the mean over features.

    $$
    c=x-\bar x,\qquad y=\frac{c}{\sqrt{\overline{c^2}+10^{-5}}}.
    $$

    The normalized output $y$ depends on $c$ through both the numerator
    and the divisor. In the backward pass, JAX adds their contributions
    to the gradient before subtracting the gradient's mean. This change
    in the order of addition can affect rounding.

    References:
        [Layer Normalization](https://arxiv.org/abs/1607.06450) defines the
        per-example normalization and the learned gain and bias.
    """

    @staticmethod
    def run(x: jax.Array) -> jax.Array:
        """Use the same centered values for the numerator and variance.

        Args:
            x: Rows of features.

        Returns:
            Each centered row divided by the square root of its variance plus 1e-5.
        """
        c = x - LayerNormPattern._mean(x)
        return c / jnp.sqrt(LayerNormPattern._mean(c * c) + 1e-5)


class InverseLayerNorm(LayerNormPattern):
    r"""Replace division by a square root with multiplication.

    All features in a row $x$ have the same divisor. This rule keeps
    JAX's calculation of the row mean $\mu$ and variance $v$. It then
    computes $r$, the reciprocal of the square root, once for the row.

    $$
    r=\operatorname{rsqrt}(v+10^{-5}),\qquad
    y_i=(x_i-\mu)r .
    $$

    Each output feature $y_i$ now needs only a subtraction and a
    multiplication. Multiplying by a rounded reciprocal can give a
    slightly different result from dividing by the square root.

    References:
        [Layer Normalization](https://arxiv.org/abs/1607.06450) defines the
        per-example normalization and the learned gain and bias.
    """

    @staticmethod
    def run(x: jax.Array) -> jax.Array:
        """Multiply each row by its reciprocal standard deviation.

        Args:
            x: Rows of features.

        Returns:
            Centered rows scaled by 1 / sqrt(variance + 1e-5).
        """
        variance = jnp.var(x, axis=-1, keepdims=True)
        return (x - LayerNormPattern._mean(x)) * jax.lax.rsqrt(variance + 1e-5)


class SharedInverseLayerNorm(LayerNormPattern):
    r"""Compute the centered values once and reuse them to calculate variance.

    LayerNorm needs the same centered values to calculate the variance
    and the normalized output $y$. This rule subtracts the mean from
    each feature in the input row $x$ once. It uses the resulting row
    $c$ to compute a single multiplier $r$ for all features. A bar
    denotes the row mean.

    $$
    c=x-\bar x,\qquad r=\operatorname{rsqrt}(\overline{c^2}+10^{-5}),
    \qquad y=c\,r .
    $$

    JAX can now reuse $c$ when it multiplies each feature by $r$.
    Sharing the subtraction and replacing division with multiplication
    can both change how the gradient rounds.

    References:
        [Layer Normalization](https://arxiv.org/abs/1607.06450) defines the
        per-example normalization and the learned gain and bias.
    """

    @staticmethod
    def run(x: jax.Array) -> jax.Array:
        """Compute variance from the same values that will be scaled.

        Args:
            x: Rows of features.

        Returns:
            Centered rows scaled by 1 / sqrt(variance + 1e-5).
        """
        c = x - LayerNormPattern._mean(x)
        return c * jax.lax.rsqrt(LayerNormPattern._mean(c * c) + 1e-5)


class RowDotLayerNorm(LayerNormPattern):
    r"""Express the sum of squared deviations as a dot product.

    LayerNorm computes the variance $v$ by averaging the squares of the
    centered features. For a row $x$ of $D$ features, $c$ is the row
    after subtracting its mean. The dot product of $c$ with itself
    gives the sum of those squares.

    $$
    c=x-\operatorname{mean}(x),\qquad
    v=\frac{\langle c,c\rangle}{D},\qquad y=\frac{c}{\sqrt{v+10^{-5}}}.
    $$

    Expressing the sum as a dot product lets XLA multiply and add the
    features without storing a row of squares. If the device adds the
    products in a different order, the normalized output $y$ can round
    differently.

    References:
        [Layer Normalization](https://arxiv.org/abs/1607.06450) defines the
        per-example normalization and the learned gain and bias.
    """

    @staticmethod
    def run(x: jax.Array) -> jax.Array:
        """Take the dot product of each centered row with itself.

        Args:
            x: Rows of features.

        Returns:
            Rows normalized using the mean of their squared deviations.
        """
        c = x - LayerNormPattern._mean(x)
        variance = jnp.einsum("...i,...i->...", c, c)[..., None] / x.shape[-1]
        return c / jnp.sqrt(variance + 1e-5)
