"""Accumulate both scalar gradients of a weighted residual sum in one reduction.

Both rules use custom backward passes. They do not support forward-mode JVPs.
The two products are summed in at least float32. Low-precision gradients can
differ substantially from the original sums, especially near cancellation.
"""

from collections.abc import Iterable, Mapping
from typing import Any
import jax
import jax.numpy as jnp
from jax.extend import core

from theseus.model.flextape import FlexTape
from theseus.model.layers.rmsnorm import rms

Array = jax.Array
_Inputs = tuple[Array, Array, Array, Array]
_EPSILON = 2.0**-23


class PairedBlend(FlexTape):
    r"""Combine the two scalar gradients of a weighted sum.

    The weighted sum $h$ combines two arrays $x$ and $z$ of the same shape. Each
    scalar weight, $a$ or $b$, applies to every element. The gradient $g$ of the
    loss $L$ with respect to $h$ therefore contributes to both weight gradients at
    every position $i$.

    $$
    h = ax + bz, \qquad
    \left(\frac{\partial L}{\partial a}, \frac{\partial L}{\partial b}\right)
    = \sum_i \left(g_i x_i, g_i z_i\right).
    $$

    Two separate sums can read the entire gradient array twice. This FlexTape
    keeps a pair of running totals, one for each weight, so the compiler can read
    $g$ once. It adds the products in at least float32. The result can differ
    substantially from a low-precision sum when positive and negative terms
    cancel.

    References:
        [nanochat GPT](https://github.com/karpathy/nanochat/blob/master/nanochat/gpt.py#L456)
        blends the residual and the initial embedding with two learned scalars.
        The paired gradient sum is the change made here.
    """

    @staticmethod
    def _gradients(inputs: _Inputs, grad: Array) -> _Inputs:
        """Compute the two array gradients and sum the scalar gradients together."""
        x, z, a, b = inputs
        dtype = jnp.promote_types(grad.dtype, jnp.float32)
        zero = jnp.zeros((), dtype)

        def add(
            left: tuple[Array, Array], right: tuple[Array, Array]
        ) -> tuple[Array, Array]:
            """Accumulate corresponding products without mixing the two gradients."""
            return left[0] + right[0], left[1] + right[1]

        products = ((grad * x).astype(dtype), (grad * z).astype(dtype))
        da, db = jax.lax.reduce(products, (zero, zero), add, tuple(range(x.ndim)))
        return (
            (grad * a).astype(x.dtype),
            (grad * b).astype(z.dtype),
            da.astype(a.dtype),
            db.astype(b.dtype),
        )

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Try only pairs of equally shaped arrays and two scalar weights.

        Args:
            producers: Operations that produced the values in the traced function.

        Yields:
            Two array types followed by two scalar types.
        """
        for eq in producers.values():
            if eq.primitive is jax.lax.mul_p:
                scalar, x = (v.aval for v in eq.invars)
                if (
                    isinstance(x, jax.core.ShapedArray)
                    and isinstance(scalar, jax.core.ShapedArray)
                    and x.ndim
                    and scalar.ndim == 0
                    and jnp.issubdtype(x.dtype, jnp.floating)
                    and jnp.issubdtype(scalar.dtype, jnp.floating)
                ):
                    yield x, x, scalar, scalar

    @staticmethod
    def match(x: Array, z: Array, a: Array, b: Array) -> Array:
        """Find a weighted sum of two arrays.

        Args:
            x: First array.
            z: Second array with the same shape.
            a: Scalar multiplier for x.
            b: Scalar multiplier for z.

        Returns:
            The elementwise weighted sum.
        """
        return a * x + b * z

    @staticmethod
    @jax.custom_vjp
    def run(x: Array, z: Array, a: Array, b: Array) -> Array:
        """Keep the weighted sum and combine the scalar reductions in backward.

        Args:
            x: First array.
            z: Second array with the same shape.
            a: Scalar multiplier for x.
            b: Scalar multiplier for z.

        Returns:
            The elementwise weighted sum.
        """
        return PairedBlend.match(x, z, a, b)

    @staticmethod
    def _forward(x: Array, z: Array, a: Array, b: Array) -> tuple[Array, _Inputs]:
        """Keep the original inputs for the two gradient products."""
        return PairedBlend.match(x, z, a, b), (x, z, a, b)


PairedBlend.run.defvjp(PairedBlend._forward, PairedBlend._gradients)


class PairedBlendRMS(PairedBlend):
    r"""Rebuild a normalized weighted sum while computing both scalar gradients.

    The scalar weights $a$ and $b$ mix two arrays $x$ and $z$ into $h$. Each row
    has $d$ features along its last axis. Multiplying a row by its inverse root
    mean square $r$ gives the normalized output $y$.

    $$
    h = ax + bz, \qquad
    r = \left(\frac{1}{d}\sum_{i=1}^d h_i^2 + 2^{-23}\right)^{-1/2},
    \qquad y = rh.
    $$

    The backward pass needs $y$ to calculate how the loss $L$ changes with $h$.
    Keeping all of $y$ would cost a float32 value per feature. This FlexTape saves
    the inputs and one number $r$ per row. When the gradient $g$ arrives at $y$,
    it rebuilds $h$ and $y$ and scales $g$ by $r$ to get $v$.

    $$
    v = rg, \qquad
    \frac{\partial L}{\partial h_i} =
    v_i - y_i\frac{1}{d}\sum_{j=1}^{d} v_j y_j.
    $$

    Rebuilding the rows costs extra arithmetic. The backward pass then uses the
    gradient of $h$ to compute both weight gradients together, just as in
    ``PairedBlend``. Accumulating in float32 can change low-precision gradients
    when terms cancel.

    References:
        [nanochat GPT](https://github.com/karpathy/nanochat/blob/master/nanochat/gpt.py#L456)
        uses the weighted residual sum.
        ``theseus.model.layers.rmsnorm.rms`` defines the normalization matched here.
    """

    @staticmethod
    def match(x: Array, z: Array, a: Array, b: Array) -> Array:
        """Find a weighted sum followed by RMS normalization.

        Args:
            x: First array with features on the last axis.
            z: Second array with the same shape.
            a: Scalar multiplier for x.
            b: Scalar multiplier for z.

        Returns:
            The normalized sum in the sum's original dtype.
        """
        y = PairedBlend.match(x, z, a, b)
        return rms(y.astype(jnp.float32), _EPSILON).astype(y.dtype)

    @staticmethod
    @jax.custom_vjp
    def run(x: Array, z: Array, a: Array, b: Array) -> Array:
        """Save the original inputs and one inverse RMS per row for backward.

        Args:
            x: First array with features on the last axis.
            z: Second array with the same shape.
            a: Scalar multiplier for x.
            b: Scalar multiplier for z.

        Returns:
            The normalized sum in the sum's original dtype.
        """
        return PairedBlendRMS.match(x, z, a, b)

    @staticmethod
    def _normalized_forward(
        x: Array, z: Array, a: Array, b: Array
    ) -> tuple[Array, tuple[_Inputs, Array]]:
        """Keep the inverse RMS so backward need not sum the squares again."""
        value = PairedBlend.match(x, z, a, b)
        row = value.astype(jnp.float32)
        r = jax.lax.rsqrt(jnp.square(row).mean(-1, keepdims=True) + _EPSILON)
        return (row * r).astype(value.dtype), ((x, z, a, b), r)

    @staticmethod
    def _backward(saved: tuple[_Inputs, Array], grad: Array) -> _Inputs:
        """Recompute the normalized rows before differentiating the weighted sum."""
        inputs, r = saved
        y = PairedBlend.match(*inputs).astype(jnp.float32) * r
        v = grad.astype(jnp.float32) * r
        dx = v - y * (v * y).mean(-1, keepdims=True)
        return PairedBlend._gradients(inputs, dx.astype(grad.dtype))


PairedBlendRMS.run.defvjp(PairedBlendRMS._normalized_forward, PairedBlendRMS._backward)
