"""Reuse normalization when two branches read the same features.

Sharing a normalized value also changes where gradients from the two
branches are added. In low precision this can change the input gradient.
"""

from collections.abc import Iterable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax.extend import core

from theseus.model.flextape import FlexTape
from .layernorm_affine import AffinePattern


class ParallelPattern(FlexTape):
    r"""Find two learned normalizations of one feature row x.

    Two branches of a model can normalize the same row $x$ and still
    learn different scales and biases. Each branch computes the mean and
    variance in float32. The conversion $Q$ rounds the normalized row
    back to the input's original precision.

    $$
    n(x)=Q\left(\frac{x-\operatorname{mean}(x)}
    {\sqrt{\operatorname{var}(x)+10^{-5}}}\right),\qquad
    (y_1,y_2)=(a\odot n(x)+b,\ c\odot n(x)+d).
    $$

    The outputs $y_1$ and $y_2$ use separate scale and bias pairs
    $(a,b)$ and $(c,d)$. The symbol $\odot$ multiplies matching features.
    This pattern finds both outputs so a rule can share the calculation
    of $n(x)$ without tying the two branches' parameters together.

    References:
        ``theseus.model.layers.layernorm.LayerNorm`` defines the original
        float32 normalization and the cast before the learned scale.
    """

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Consider two pairs of vectors with the same feature width.

        Args:
            producers: Maps JAX results to their producing operations.

        Yields:
            An activation and one scale and bias pair for each branch.
        """
        for x, weight, bias in AffinePattern.match_inputs(producers):
            yield x, weight, bias, weight, bias

    @staticmethod
    def match(
        x: jax.Array, a: jax.Array, b: jax.Array, c: jax.Array, d: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Find two branches that normalize the same rows.

        Args:
            x: Rows of features.
            a: First scale vector.
            b: First bias vector.
            c: Second scale vector.
            d: Second bias vector.

        Returns:
            The two independently normalized and scaled outputs.
        """
        return AffinePattern.match(x, a, b), AffinePattern.match(x, c, d)


class ShareParallelNorm(ParallelPattern):
    r"""Normalize one input for two independently learned branches.

    When two branches normalize the same row $x$, each computes the same
    mean and variance. This rule computes the normalized features once
    and rounds them to the input's original precision to get $n$.

    $$
    n=\operatorname{cast}\left(\frac{x-\operatorname{mean}(x)}
    {\sqrt{\operatorname{var}(x)+10^{-5}}}\right),\qquad
    y_1=a\odot n+b,\qquad y_2=c\odot n+d .
    $$

    Each branch still applies its own scale and bias, either $(a,b)$
    or $(c,d)$. The symbol $\odot$ multiplies matching features.
    Because both outputs use $n$, JAX adds the two gradients before
    differentiating the normalization. That can change rounding.

    References:
        ``theseus.model.layers.layernorm.LayerNorm`` defines the original
        float32 normalization and the cast before the learned scale.
    """

    @staticmethod
    def run(
        x: jax.Array, a: jax.Array, b: jax.Array, c: jax.Array, d: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Share the rounded features between the two branches.

        Args:
            x: Rows of features.
            a: First scale vector.
            b: First bias vector.
            c: Second scale vector.
            d: Second bias vector.

        Returns:
            Both branches in their original order.
        """
        n = AffinePattern._features(x)
        return a * n + b, c * n + d


class PackParallelNorm(ParallelPattern):
    r"""Apply both sets of learned parameters with one broadcast.

    Normally each branch normalizes the same input and then applies
    its own scale and bias. This rule normalizes the rows once and
    rounds them to the input's original precision to get $n$.

    It stacks the two scales $a,c$ into $W$ and the two biases $b,d$
    into $B$. The first index $k$ identifies the branch, $j$ the row
    and $i$ the feature.

    $$
    W=\begin{bmatrix}a\\c\end{bmatrix},\qquad
    B=\begin{bmatrix}b\\d\end{bmatrix},\qquad
    Y_{kji}=W_{ki}n_{ji}+B_{ki}.
    $$

    JAX can now apply both sets of parameters in one calculation.
    The rule returns the two slices of $Y$ as separate outputs.
    The combined array can require extra temporary memory.

    References:
        ``theseus.model.layers.layernorm.LayerNorm`` defines the original
        float32 normalization and the cast before the learned scale.
    """

    @staticmethod
    def run(
        x: jax.Array, a: jax.Array, b: jax.Array, c: jax.Array, d: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Apply both pairs of learned parameters in a single broadcast.

        Args:
            x: Rows of features.
            a: First scale vector.
            b: First bias vector.
            c: Second scale vector.
            d: Second bias vector.

        Returns:
            The two branches after removing the leading axis.
        """
        shape = (2,) + (1,) * (x.ndim - 1) + (x.shape[-1],)
        weight = jnp.stack((a, c)).reshape(shape)
        bias = jnp.stack((b, d)).reshape(shape)
        outputs = weight * AffinePattern._features(x) + bias
        return outputs[0], outputs[1]


class WideParallelNorm(ParallelPattern):
    r"""Add the incoming branch gradients in float32.

    Two branches normalize the same features. They use the same rounded
    row $n$ but have separate scale and bias vectors $(a,b)$ and $(c,d)$.
    The symbol $\odot$ multiplies corresponding features.

    $$
    y_1=a\odot n+b,\qquad y_2=c\odot n+d .
    $$

    Each branch normally computes its own gradient through LayerNorm.
    This rule combines the gradients $p$ and $q$ from the two outputs
    $y_1$ and $y_2$ after multiplying each by its branch's scale.
    It converts both products to float32 before adding them.

    $$
    g=\operatorname{float32}(p\odot a)+\operatorname{float32}(q\odot c).
    $$

    The backward pass can now differentiate LayerNorm once using the
    combined gradient $g$. Adding the products in float32 changes where
    rounding occurs. The custom reverse pass does not support ``jax.jvp``.

    References:
        ``theseus.model.layers.layernorm.LayerNorm`` defines the original
        float32 normalization and the cast before the learned scale.
    """

    @staticmethod
    @jax.custom_vjp
    def run(
        x: jax.Array, a: jax.Array, b: jax.Array, c: jax.Array, d: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Keep the centered features and both scale vectors for backward.

        Args:
            x: Rows of features.
            a: First scale vector.
            b: First bias vector.
            c: Second scale vector.
            d: Second bias vector.

        Returns:
            Both branches in their original order.
        """
        return ShareParallelNorm.run(x, a, b, c, d)

    @staticmethod
    def _forward(
        x: jax.Array, a: jax.Array, b: jax.Array, c: jax.Array, d: jax.Array
    ) -> Any:
        """Save one centered array for both branches."""
        n, (centered, scale) = AffinePattern._center(x)
        return (a * n + b, c * n + d), (centered, scale, a, c)

    @staticmethod
    def _backward(saved: Any, grads: tuple[jax.Array, jax.Array]) -> Any:
        """Accumulate in float32 and apply the common normalization derivative once."""
        centered, scale, a, c = saved
        p, q = grads
        n = (centered / scale).astype(a.dtype)
        grad = (p * a).astype(jnp.float32) + (q * c).astype(jnp.float32)
        dx = AffinePattern._input_gradient(centered, scale, grad)
        return (
            dx.astype(a.dtype),
            *AffinePattern._parameters(n, p),
            *AffinePattern._parameters(n, q),
        )


WideParallelNorm.run.defvjp(WideParallelNorm._forward, WideParallelNorm._backward)
