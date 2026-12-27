"""Alternative reductions for RMS normalization with a learned feature scale.

Each rule saves the input, the scale and one inverse RMS per row. Backward
reconstructs the normalized features instead of retaining another full array.
Choose one rule at a time. Changing the order of operations can change rounding.
These rules use a custom backward pass and do not support forward-mode JVPs.
"""

from collections.abc import Iterable, Mapping
from math import gcd, prod
from typing import Any

import jax
import jax.numpy as jnp
from jax.extend import core

from theseus.model.flextape import FlexTape
from theseus.model.layers.rmsnorm import rms

Array = jax.Array
_Saved = tuple[Array, Array, Array]


class LearnedRMS(FlexTape):
    r"""Reconstruct learned RMS normalization from one saved scalar per row.

    Each input row $x$ has $d$ features along the last axis. Multiplying all of
    them by the row's inverse root mean square $r$ gives the normalized row $y$.
    Each learned weight $w_i$ then scales one feature to produce the output $z$.

    $$
    r = \left(\frac{1}{d}\sum_{i=1}^d x_i^2 + 10^{-6}\right)^{-1/2},
    \qquad y = rx, \qquad z_i = w_i y_i.
    $$

    JAX can keep the entire float32 array $y$ until the backward pass needs it to
    calculate the weight gradients. This FlexTape saves the original input, the
    weights and one value of $r$ per row. It multiplies $x$ by $r$ again during
    the backward pass to avoid storing $y$.

    The RMS rules below match the same calculation, so only one can apply to a
    given row. Their custom backward passes do not support forward-mode
    differentiation.

    References:
        [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)
        introduces normalization by the root mean square.
        [Liger RMSNorm](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/rms_norm.py#L114-L122)
        caches the inverse root mean square for each row.
    """

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Find one learned weight per feature.

        Args:
            producers: Operations that produced the values in the traced function.

        Yields:
            An array and a weight vector matching its last axis.
        """
        weights = {
            v.aval
            for eq in producers.values()
            for v in eq.invars
            if isinstance(v, core.Var)
            and isinstance(v.aval, jax.core.ShapedArray)
            and v.aval.ndim == 1
            and jnp.issubdtype(v.aval.dtype, jnp.floating)
        }
        for eq in producers.values():
            if eq.primitive is not core.primitives.custom_jvp_call_p or not eq.invars:
                continue
            # Follow the cast back to the original input. Matching the float32
            # calculation inside the casts would retain the larger array.
            row = eq.invars[0]
            cast = producers.get(row) if isinstance(row, core.Var) else None
            if cast is not None and cast.primitive is jax.lax.convert_element_type_p:
                row = cast.invars[0]
            x = row.aval
            if (
                isinstance(x, jax.core.ShapedArray)
                and x.ndim
                and jnp.issubdtype(x.dtype, jnp.floating)
            ):
                for weight in weights:
                    if weight.shape == x.shape[-1:]:
                        yield x, weight

    @staticmethod
    def match(x: Array, weight: Array) -> Array:
        """Find learned RMS normalization with epsilon 1e-6.

        Args:
            x: Input with features on the last axis.
            weight: One multiplier for each feature.

        Returns:
            Normalized and scaled features in the input dtype.
        """
        return (rms(x.astype(jnp.float32), 1e-6) * weight.astype(jnp.float32)).astype(
            x.dtype
        )

    @classmethod
    def run(cls, x: Array, weight: Array) -> Array:
        """Keep the inverse RMS so backward can reconstruct each normalized row.

        Args:
            x: Input with features on the last axis.
            weight: One multiplier for each feature.

        Returns:
            Normalized and scaled features in the input dtype.
        """
        apply = jax.custom_vjp(lambda row, w: cls._forward(row, w)[0])
        apply.defvjp(cls._forward, cls._backward)
        return apply(x, weight)

    @staticmethod
    def _mean_square(x: Array) -> Array:
        """Compute the mean square of each row in float32."""
        return jnp.square(x.astype(jnp.float32)).mean(-1, keepdims=True)

    @classmethod
    def _forward(cls, x: Array, weight: Array) -> tuple[Array, _Saved]:
        """Save the original operands and a single number per row."""
        r = jax.lax.rsqrt(cls._mean_square(x) + 1e-6)
        y = x.astype(jnp.float32) * r
        return (y * weight.astype(jnp.float32)).astype(x.dtype), (x, weight, r)

    @classmethod
    def _backward(cls, saved: _Saved, grad: Array) -> tuple[Array, Array]:
        """Recover the normalized rows and restore each gradient's original dtype."""
        x, weight, r = saved
        row, w, g = (
            x.astype(jnp.float32),
            weight.astype(jnp.float32),
            grad.astype(jnp.float32),
        )
        y = row * r
        dx = cls._input_gradient(row, w, r, y, g)
        dw = cls._weight_gradient(y, g)
        return dx.astype(x.dtype), dw.astype(weight.dtype)

    @staticmethod
    def _input_gradient(x: Array, w: Array, r: Array, y: Array, g: Array) -> Array:
        """Subtract the component of the scaled gradient along the normalized row."""
        v = (g * w) * r
        return v - y * (v * y).mean(-1, keepdims=True)

    @staticmethod
    def _weight_gradient(y: Array, g: Array) -> Array:
        """Accumulate each feature's weight gradient across all rows."""
        return (y * g).sum(axis=tuple(range(y.ndim - 1)))


class DotSquareRMS(LearnedRMS):
    r"""Find the root mean square using a dot product.

    RMS normalization starts by squaring the $d$ features of a row $x$ and
    averaging them to get $m$. A dot product of the row with itself gives the same
    sum of squares. The weight $w_i$ still scales feature $i$ of the output $z$.

    $$
    m = \frac{1}{d}\sum_{i=1}^d x_i^2 = \frac{x \cdot x}{d},
    \qquad z_i = \frac{w_i x_i}{\sqrt{m + 10^{-6}}}.
    $$

    This FlexTape asks JAX for that dot product. The compiler can multiply and
    accumulate in float32 without writing a separate array of squares to memory.
    The order of additions can change rounding.

    References:
        ``theseus.model.layers.rmsnorm.RMSNorm`` computes the learned normalization.
        This rule changes how the mean square is evaluated.
    """

    @staticmethod
    def _mean_square(x: Array) -> Array:
        """Accumulate the dot product in float32, even for lower-precision inputs."""
        if x.dtype.itemsize > 4:
            x = x.astype(jnp.float32)
        total = jnp.einsum(
            "...d,...d->...",
            x,
            x,
            preferred_element_type=jnp.float32,
            precision=jax.lax.Precision.HIGHEST,
        )
        return total[..., None] / x.shape[-1]


class TiledSquareRMS(LearnedRMS):
    r"""Split the sum of squares into independent groups of features.

    RMS normalization needs the mean square $m$ across all $d$ features of a row
    $x$. This FlexTape divides the row into groups of $s$ consecutive features. It
    uses the greatest common divisor of $d$ and 128 so each group fits exactly,
    with no padding. Each group $k$ produces a partial sum $p_k$.

    $$
    s = \gcd(d,128), \qquad
    p_k = \sum_{j=0}^{s-1} x_{ks+j}^2, \qquad
    m = \frac{1}{d}\sum_{k=0}^{d/s-1} p_k.
    $$

    The compiler can calculate the group sums in parallel before combining them.
    The extra sum can cost more on short rows and can change rounding. The learned
    weights and the rest of the normalization stay the same.

    References:
        ``theseus.model.layers.rmsnorm.rms`` uses the mean square of each row.
        This rule divides that calculation into two reductions.
    """

    @staticmethod
    def _mean_square(x: Array) -> Array:
        """Choose a group size that divides the row without padding."""
        width = x.shape[-1]
        size = gcd(width, 128)
        squares = jnp.square(x.astype(jnp.float32)).reshape(
            *x.shape[:-1], width // size, size
        )
        return squares.sum(-1).sum(-1, keepdims=True) / width


class DotWeightRMS(LearnedRMS):
    r"""Compute each learned weight gradient as a dot product across rows.

    Every row uses the same learned weight $w_i$ for feature $i$. Its gradient
    must include every row's contribution. Here $y$ contains the normalized
    features before weighting, and $g$ is the gradient of the loss $L$ with
    respect to the weighted output. The row index $t$ runs over all axes except
    the last.

    $$
    \frac{\partial L}{\partial w_i}
    = \sum_t y_{ti} g_{ti}
    = y_{:,i} \cdot g_{:,i}.
    $$

    The usual expression multiplies $y$ by $g$ element by element and sums each
    column. This FlexTape asks for one dot product per column so JAX can
    accumulate the products without storing the full array. Changing the order of
    additions can change rounding.

    References:
        [Liger RMSNorm](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/rms_norm.py#L213-L223)
        sums the same weight-gradient products over rows. This rule uses
        a separate dot product per feature.
    """

    @staticmethod
    def _weight_gradient(y: Array, g: Array) -> Array:
        """Treat each feature as a column spanning all input rows."""
        shape = (prod(y.shape[:-1]), y.shape[-1])
        return jnp.einsum(
            "nd,nd->d",
            y.reshape(shape),
            g.reshape(shape),
            precision=jax.lax.Precision.HIGHEST,
        )


class RawRowRMS(LearnedRMS):
    r"""Use the original row for the gradient projection, then restore its scale.

    The backward pass normally uses the normalized row to calculate a correction
    to the input gradient. This FlexTape uses the original row $x$ of $d$ features
    to compute the average $q$ in the gradient of the loss $L$. Here $v$ is the
    incoming loss gradient multiplied by the learned feature weights, and $r$ is
    the row's inverse root mean square.

    $$
    q = \frac{1}{d}\sum_{i=1}^d v_i x_i,
    \qquad \nabla_x L = r\big(v - (qr^2)x\big).
    $$

    The backward pass multiplies the single value $q$ by $r$ twice. This avoids
    scaling each feature inside the average. The weight gradient still needs the
    normalized row. Products involving the original features can round differently
    or overflow.

    References:
        [Liger RMSNorm](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/rms_norm.py#L187-L212)
        also forms the gradient sum against the original input and applies
        the cached inverse scale separately.
    """

    @staticmethod
    def _input_gradient(x: Array, w: Array, r: Array, y: Array, g: Array) -> Array:
        """Apply the inverse RMS to the row sum instead of every summand."""
        v = g * w
        dot = (v * x).mean(-1, keepdims=True)
        return (v - x * ((dot * r) * r)) * r


class SharedProductRMS(LearnedRMS):
    r"""Reuse one product in both normalization gradients.

    Each row $t$ of the input $x$ has $d$ features. Its inverse root mean square
    $r_t$ scales the row to give $y$. The learned weights $w$ then scale the
    features individually. The gradient $g$ of the loss $L$ at that output
    contributes to both the weight and input gradients.

    $$
    \begin{aligned}
    p_{ti} &= y_{ti} g_{ti}, &
    \frac{\partial L}{\partial w_i} &= \sum_t p_{ti}, \\
    q_t &= \frac{1}{d}\sum_{i=1}^d p_{ti} w_i, &
    \frac{\partial L}{\partial x_{ti}} &= r_t(g_{ti}w_i - y_{ti}q_t).
    \end{aligned}
    $$

    For each feature $i$, the weight gradient sums products $p$ down a column. The
    input gradient needs a correction $q_t$ across each row. This FlexTape
    multiplies $y$ by $g$ first in both calculations so JAX can reuse $p$.
    Multiplying by the weights in a different order can change rounding.

    References:
        ``theseus.model.layers.rmsnorm.RMSNorm`` supplies the learned scale
        and ``theseus.model.layers.rmsnorm.rms`` defines the row derivative.
    """

    @staticmethod
    def _input_gradient(x: Array, w: Array, r: Array, y: Array, g: Array) -> Array:
        """Form the same product used to compute the learned weight gradient."""
        dot = ((y * g) * w).mean(-1, keepdims=True)
        return (g * w - y * dot) * r


class ScaleLastRMS(LearnedRMS):
    r"""Apply each row's inverse RMS once at the end of the input gradient.

    The backward pass uses a row's inverse root mean square $r$ to scale every
    feature of the input gradient. Here $x$ is one input row, $y = rx$ is the
    normalized row, and $v$ is the incoming loss gradient multiplied by the
    learned feature weights. The formula gives the input gradient of the loss $L$.
    Both means span the feature axis. The symbol $\odot$ means elementwise
    multiplication.

    $$
    \nabla_x L
    = rv - y\,\operatorname{mean}(y \odot (rv))
    = r\big(v - y\,\operatorname{mean}(y \odot v)\big).
    $$

    In the first expression the row average depends on the scaled gradient. This
    FlexTape uses the second expression so JAX can calculate the average directly
    from $y$ and $v$. It applies $r$ only to the final difference. Moving that
    multiplication can change rounding.

    References:
        ``theseus.model.layers.rmsnorm.rms`` defines the normalization derivative
        whose row scale is moved here.
    """

    @staticmethod
    def _input_gradient(x: Array, w: Array, r: Array, y: Array, g: Array) -> Array:
        """Apply the row scale only after subtracting the projected gradient."""
        v = g * w
        return (v - y * (y * v).mean(-1, keepdims=True)) * r
