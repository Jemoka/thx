"""Recover the input to a matrix multiplication during the backward pass.

The projection's weight gradient needs the scaled and shifted features.
Each rule restores them from a different point in LayerNorm. Opt in only
after checking the surrounding computation. Changing what survives to
backward can change rounding even in the forward pass. These reverse
rules do not support jax.jvp.
"""

from collections.abc import Iterable, Mapping
from functools import partial
from typing import Any, Literal

import jax
import jax.numpy as jnp
from jax.extend import core

from theseus.model.flextape import FlexTape
from .layernorm_affine import AffinePattern
from .layernorm_shared import LayerNormPattern


_Save = Literal["input", "cast", "stats", "normalized"]


class ProjectionPattern(FlexTape):
    r"""Find LayerNorm followed by a learned transformation and projection.

    LayerNorm rounds the normalized features $N$ back to the input's
    original precision. It scales feature $i$ in each row $j$ by $w_i$ and
    adds the bias $b_i$. The resulting array $Z$ is the input to the
    matrix multiplication that produces $Y$.

    $$
    Z_{ji}=w_i N_{ji}+b_i,\qquad Y=ZK,\qquad \nabla_K L=Z^\top G .
    $$

    Here $G$ is the gradient of the loss $L$ with respect to $Y$.
    To compute the gradient of the matrix $K$, the backward pass needs
    $Z$ again. A rule that matches both operations can recreate $Z$
    from earlier values and avoid keeping another full array in memory.

    References:
        ``theseus.model.layers.layernorm.LayerNorm`` defines the original
        float32 normalization and the cast before the learned scale.
    """

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Find projections whose input width matches the normalized rows.

        Args:
            producers: Maps JAX results to their producing operations.

        Yields:
            A candidate activation, scale, bias and projection matrix.
        """
        matrices = {
            eq.invars[1].aval
            for eq in producers.values()
            if eq.primitive is jax.lax.dot_general_p
            and isinstance(eq.invars[1].aval, jax.core.ShapedArray)
            and eq.invars[1].aval.ndim == 2
        }
        for x, weight, bias in AffinePattern.match_inputs(producers):
            for matrix in matrices:
                if matrix.shape[0] == x.shape[-1] and matrix.dtype == x.dtype:
                    yield x, weight, bias, matrix

    @staticmethod
    def match(
        x: jax.Array, weight: jax.Array, bias: jax.Array, kernel: jax.Array
    ) -> jax.Array:
        """Find a projection of scaled and shifted normalized features.

        Args:
            x: Rows of features.
            weight: One multiplier per feature.
            bias: One offset per feature.
            kernel: Matrix shaped [features, outputs].

        Returns:
            One row of projected values for each input row.
        """
        return AffinePattern.match(x, weight, bias) @ kernel

    @staticmethod
    @partial(jax.custom_vjp, nondiff_argnums=(0,))
    def _project(
        save: _Save, x: jax.Array, weight: jax.Array, bias: jax.Array, kernel: jax.Array
    ) -> jax.Array:
        """Use the original projection when no gradient is requested."""
        return ProjectionPattern.match(x, weight, bias, kernel)

    @staticmethod
    def _forward(
        save: _Save, x: jax.Array, weight: jax.Array, bias: jax.Array, kernel: jax.Array
    ) -> Any:
        """Save the values needed to rebuild the projection input during backpropagation."""
        if save == "input":
            return ProjectionPattern.match(x, weight, bias, kernel), (
                (x,),
                weight,
                bias,
                kernel,
            )
        normalized, mean, scale = LayerNormPattern._normalize(x.astype(jnp.float32))
        n = normalized.astype(x.dtype)
        retained: tuple[jax.Array, ...]
        if save == "cast":
            retained = (x, n)
        elif save == "stats":
            retained = (x, mean, scale)
        else:
            retained = (normalized, scale)
        return (weight * n + bias) @ kernel, (retained, weight, bias, kernel)

    @staticmethod
    def _backward(save: _Save, saved: Any, grad: jax.Array) -> Any:
        """Restore the left operand for the kernel gradient without redoing the projection."""
        retained, weight, bias, kernel = saved
        dy = grad @ kernel.T
        if save == "input":
            z, back = jax.vjp(AffinePattern.match, retained[0], weight, bias)
            dx, dw, db = back(dy)
        else:
            g = (dy * weight).astype(jnp.float32)
            if save == "cast":
                x, n = retained
                _, back = jax.vjp(LayerNormPattern.match, x.astype(jnp.float32))
                dx = back(g)[0]
            elif save == "stats":
                x, mean, scale = retained
                c = x.astype(jnp.float32) - mean
                n = (c / scale).astype(dy.dtype)
                dx = AffinePattern._input_gradient(c, scale, g)
            else:
                normalized, scale = retained
                n = normalized.astype(dy.dtype)
                dx = (
                    g
                    - LayerNormPattern._mean(g)
                    - normalized * LayerNormPattern._mean(g * normalized)
                ) / scale
            z = weight * n + bias
            dw, db = AffinePattern._parameters(n, dy)
        rows = tuple(range(z.ndim - 1))
        dk = jax.lax.dot_general(z, grad, ((rows, rows), ((), ())))
        return dx.astype(weight.dtype), dw, db, dk


ProjectionPattern._project.defvjp(
    ProjectionPattern._forward, ProjectionPattern._backward
)


class ReplayProjection(ProjectionPattern):
    r"""Recompute all of LayerNorm for the matrix gradient.

    LayerNorm normalizes each row of $X$ and rounds it back to the
    input's original precision to get $N$. The scale $w$ multiplies each
    feature separately, as indicated by $\odot$. Adding the bias $b$
    gives the rows $Z$ that the projection matrix $K$ maps to $Y$.

    $$
    N=\operatorname{cast}(\operatorname{LayerNorm}(X)),\qquad
    Z=w\odot N+b,\qquad Y=ZK .
    $$

    The backward pass needs $Z$ to compute the gradient of $K$.
    This rule saves only the original inputs $X,w,b,K$. It recomputes
    the row means, variances and scaled features to recover $Z$.
    It never needs to repeat the forward matrix multiplication.

    Given the gradient $G$ of the loss $L$ with respect to $Y$,
    the backward pass computes the two gradients below.

    $$
    \nabla_Z L=G K^\top,\qquad \nabla_K L=Z^\top G .
    $$

    References:
        [Korthikanti et al.](https://arxiv.org/abs/2205.05198) describe selective
        recomputation of activations in transformer training.
    """

    @staticmethod
    def run(
        x: jax.Array, weight: jax.Array, bias: jax.Array, kernel: jax.Array
    ) -> jax.Array:
        """Save only the original operands for backward.

        Args:
            x: Rows of features.
            weight: One multiplier per feature.
            bias: One offset per feature.
            kernel: Matrix shaped [features, outputs].

        Returns:
            The projected rows.
        """
        return ProjectionPattern._project("input", x, weight, bias, kernel)


class ProjectSavedCast(ProjectionPattern):
    r"""Recover a projection's left operand from rounded features.

    For each row of $X$, LayerNorm computes normalized values in float32
    and rounds them back to the input's original precision to get $N$.
    The scale $w$ multiplies each feature separately, as indicated by
    $\odot$. The model adds the bias $b$ before multiplying by $K$.

    $$
    N=\operatorname{cast}(\operatorname{LayerNorm}(X)),\qquad
    Y=(w\odot N+b)K .
    $$

    The backward pass needs $N$ for the scale gradient. Keeping $N$
    also lets the rule recreate the input to the matrix multiplication
    by repeating just the scale and bias operations. Here $G$ is the
    gradient of the loss $L$ with respect to $Y$.

    $$
    \nabla_K L=(w\odot N+b)^\top G .
    $$

    The rule avoids saving the scaled features, but keeps $X$ so it
    can recompute each row's mean and variance for the input gradient.

    References:
        ``theseus.model.layers.layernorm.LayerNorm`` defines the original
        float32 normalization and the cast before the learned scale.
    """

    @staticmethod
    def run(
        x: jax.Array, weight: jax.Array, bias: jax.Array, kernel: jax.Array
    ) -> jax.Array:
        """Reuse rounded features for the scale and matrix gradients.

        Args:
            x: Rows of features.
            weight: One multiplier per feature.
            bias: One offset per feature.
            kernel: Matrix shaped [features, outputs].

        Returns:
            The projected rows.
        """
        return ProjectionPattern._project("cast", x, weight, bias, kernel)


class ProjectSavedStatistics(ProjectionPattern):
    r"""Recover normalized rows from two saved scalars per row.

    LayerNorm computes a mean $m_j$ and a divisor $s_j$ for each row
    $x_j$. The conversion $Q$ rounds the normalized values back to the
    input's original precision. Scaling feature $i$ by $w_i$ and adding
    $b_i$ gives the input $Z$ to the projection matrix $K$.

    $$
    \begin{aligned}
    m_j &= \operatorname{mean}(x_j), &
    s_j &= \sqrt{\operatorname{var}(x_j)+10^{-5}},\\
    Z_{ji} &= w_i Q\left(\frac{x_{ji}-m_j}{s_j}\right)+b_i, &
    Y &= ZK .
    \end{aligned}
    $$

    Computing the gradient of $K$ requires $Z$ again. The rule saves
    the original input and two float32 numbers per row, $m_j$ and $s_j$.
    The backward pass can rebuild $Z$ one feature at a time without
    summing the rows again. This costs a subtraction, division, conversion,
    multiplication and addition per feature.

    References:
        [Triton Layer Normalization](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html)
        shows how saved row means and reciprocal standard deviations let
        backward reconstruct normalized features. This rule saves the divisor.
    """

    @staticmethod
    def run(
        x: jax.Array, weight: jax.Array, bias: jax.Array, kernel: jax.Array
    ) -> jax.Array:
        """Rebuild each normalized row from its saved mean and divisor.

        Args:
            x: Rows of features.
            weight: One multiplier per feature.
            bias: One offset per feature.
            kernel: Matrix shaped [features, outputs].

        Returns:
            The projected rows.
        """
        return ProjectionPattern._project("stats", x, weight, bias, kernel)


class ProjectNormalized(ProjectionPattern):
    r"""Use normalized float32 features to differentiate the projection.

    LayerNorm subtracts the mean of each input row $x$ and divides by
    $s$ to get $n$ in float32. It rounds $n$ to the input precision before
    applying the learned scale $w$ and bias $b$. The matrix $K$ then
    maps those features to the output $y$.

    $$
    s=\sqrt{\operatorname{var}(x)+10^{-5}},\qquad
    n=\frac{x-\operatorname{mean}(x)}{s},\qquad
    y=(w\odot\operatorname{cast}(n)+b)K .
    $$

    This rule keeps $n$ and $s$. The backward pass can round $n$ again
    and reapply the scale and bias to recover the input to the matrix
    multiplication. It also uses the full precision of $n$ to calculate
    the input gradient directly.

    Here $g$ is the gradient of the loss $L$ with respect to $n$.
    A bar denotes a mean over features and $\odot$ multiplies
    corresponding features.

    $$
    \nabla_x L=\frac{g-\bar g-n\,\overline{g\odot n}}{s}.
    $$

    This calculation needs no saved copy of the original input or the
    scaled features. Combining the terms this way changes rounding.

    References:
        [Triton Layer Normalization](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html)
        derives the input, scale and bias gradients.
    """

    @staticmethod
    def run(
        x: jax.Array, weight: jax.Array, bias: jax.Array, kernel: jax.Array
    ) -> jax.Array:
        """Reuse normalized features throughout backward.

        Args:
            x: Rows of features.
            weight: One multiplier per feature.
            bias: One offset per feature.
            kernel: Matrix shaped [features, outputs].

        Returns:
            The projected rows.
        """
        return ProjectionPattern._project("normalized", x, weight, bias, kernel)
