"""Share identical work across branches before JAX differentiates them.

A repeated expression gets one gradient from each branch. Sharing it lets JAX
add these gradients before differentiating the expression, which can change
how the sum rounds. Only identical inputs and weights qualify.
"""

from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
from jax.extend import core

from theseus.model.flextape import FlexTape
from theseus.model.layers.rmsnorm import rms

Array = jax.Array


class ShareNormalization(FlexTape):
    r"""Compute a repeated RMS normalization once.

    Four branches normalize the same input row $x$. Each averages the
    squares of its $d$ features and adds a small constant to avoid
    dividing by zero. The reciprocal of the square root gives the
    multiplier $r$. All four branches get the same result.

    $$
    r = \left(\frac{1}{d}\sum_{i=1}^{d}x_i^2+10^{-6}\right)^{-1/2},
    \qquad y_k = r x \quad (k=1,2,3,4).
    $$

    This FlexTape normalizes the row once in float32, converts it back
    to the input type and gives that result to each branch $k$. JAX can
    then add the four gradients before working back through the
    normalization. That avoids summing across features four times, but
    adding the gradients earlier can change rounding.

    References:
        ``theseus.model.layers.rmsnorm.rms`` implements the normalization
        and its derivative along the feature axis.
    """

    NICE = -60
    copies: ClassVar[int] = 4

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Skip scalars because RMS normalization needs a feature axis.

        Args:
            producers: Maps each result to the operation that produced it.

        Yields:
            A one-element tuple describing each input with a feature axis.
        """
        for (x,) in super().match_inputs(producers):
            if isinstance(x, jax.core.ShapedArray) and x.ndim:
                yield (x,)

    @staticmethod
    def _normalize(x: Array) -> Array:
        """Normalize the last axis in float32 and restore the input dtype."""
        return rms(x.astype(jnp.float32), 1e-6).astype(x.dtype)

    @classmethod
    def match(cls, x: Array) -> tuple[Array, ...]:
        """Find repeated normalizations of the same input.

        Args:
            x: Features shared by the branches.

        Returns:
            Each branch's normalized features.
        """
        return tuple(ShareNormalization._normalize(x) for _ in range(cls.copies))

    @classmethod
    def run(cls, x: Array) -> tuple[Array, ...]:
        """Normalize once for all branches.

        Args:
            x: Features shared by the branches.

        Returns:
            One reference per branch to the normalized features.
        """
        return (ShareNormalization._normalize(x),) * cls.copies


class ShareMLP(FlexTape):
    r"""Share the feed-forward block at the start of identical branches.

    Four branches can start with the same feed-forward block $F$.
    The normalization $N$ acts on the features $i$ of each row $x$ of $X$.
    Multiplying the normalized rows by $U$ produces the wider matrix
    $H$. The block squares its positive entries and sets the rest
    to zero. The resulting matrix $A$ has one row per token $n$ and
    one column per expanded feature $j$. The block projects these
    features back to the original width with $D$ and adds $X$.

    $$
    \begin{aligned}
    N(x) &= \frac{x}{\sqrt{\operatorname{mean}_i(x_i^2)+10^{-6}}},
    & H &= N(X)U,\\
    A_{nj} &= \max(0,H_{nj})^2,
    & F(X) &= X + AD.
    \end{aligned}
    $$

    When all four branches share $X$, $U$ and $D$, this FlexTape computes
    the block once. JAX can then add the four gradients before working
    back through the block. This avoids repeating the matrix
    multiplications but can change rounding.

    References:
        [Primer](https://arxiv.org/abs/2109.08668) uses squared ReLU in
        transformer feed-forward layers.
        ``theseus.model.layers.rmsnorm.rms`` implements N for each row.
    """

    NICE = -55
    copies: ClassVar[int] = 4

    @staticmethod
    def _block(x: Array, up: Array, down: Array) -> Array:
        """Apply the squared ReLU block and add its residual input."""
        return x + ShareProjection._dense(
            jax.nn.relu(ShareProjection._dense(ShareNormalization._normalize(x), up))
            ** 2,
            down,
        )

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Pair compatible expansion and contraction matrices.

        Args:
            producers: Maps each result to the operation that produced it.

        Yields:
            Input and matrix shapes seen in compatible projections.
        """
        products = set()
        for eq in producers.values():
            if eq.primitive is jax.lax.dot_general_p:
                x, w = (v.aval for v in eq.invars)
                if (
                    isinstance(x, jax.core.ShapedArray)
                    and isinstance(w, jax.core.ShapedArray)
                    and w.ndim == 2
                ):
                    products.add((x, w))
        for features, up in products:
            if features.ndim and features.shape[-1] == up.shape[0]:
                for _, down in products:
                    if down.shape == up.shape[::-1]:
                        yield features, up, down

    @classmethod
    def match(cls, x: Array, up: Array, down: Array) -> tuple[Array, ...]:
        """Find repeated blocks with the same inputs and weights.

        Args:
            x: Shared residual input.
            up: First projection matrix.
            down: Second projection matrix.

        Returns:
            Residual outputs from every branch.
        """
        return tuple(ShareMLP._block(x, up, down) for _ in range(cls.copies))

    @classmethod
    def run(cls, x: Array, up: Array, down: Array) -> tuple[Array, ...]:
        """Evaluate one block for all branches.

        Args:
            x: Shared residual input.
            up: First projection matrix.
            down: Second projection matrix.

        Returns:
            One reference per branch to the residual output.
        """
        return (ShareMLP._block(x, up, down),) * cls.copies


class ShareSecondNormalization(ShareNormalization):
    r"""Share the normalization after a shared feed-forward block.

    Once ``ShareMLP`` gives four branches the same output row $h$, each
    branch may normalize that row again. This FlexTape computes the
    normalized row $y$ once, averaging over features $i$. Each branch
    $k$ receives that same row.

    $$
    \begin{aligned}
    y &= \frac{h}{\sqrt{\operatorname{mean}_i(h_i^2)+10^{-6}}},
    & y_k &= y,\\
    g &= \sum_{k=1}^4 \nabla_{y_k}L,
    & \nabla_h L &= \left(\frac{\partial y}{\partial h}\right)^\top g.
    \end{aligned}
    $$

    Each branch contributes a gradient of the loss $L$ with respect to
    its output $y_k$. JAX adds these contributions into $g$ and uses
    that sum to compute the gradient at $h$ once. Adding the gradients
    earlier can change how the result rounds.

    References:
        ``theseus.model.layers.rmsnorm.rms`` defines the normalization
        differentiated after the branch gradients are added.
    """

    NICE = -50


class ShareProjection(FlexTape):
    r"""Project shared features once before the branches diverge.

    Four branches multiply the same feature rows $X$ by the same
    weights $W$. Although every branch gets the same output, each may
    use it differently. That gives each branch $k$ its own gradient of
    the loss $L$ with respect to its output $Y_k$.

    $$
    Y_k = XW,\qquad S = \sum_{k=1}^{4}\nabla_{Y_k}L,\qquad
    \nabla_X L = SW^\top,\qquad \nabla_W L = X^\top S.
    $$

    This FlexTape computes the shared output once. JAX adds the four
    output gradients into $S$ before computing the gradients for $X$
    and $W$. Each backward multiplication now runs once for all four
    branches. Adding the gradients earlier can change rounding.

    References:
        [Flax Dense](https://flax-linen.readthedocs.io/en/latest/api_reference/flax.linen/layers.html#flax.linen.Dense)
        defines the projection over the last input axis.
    """

    NICE = -45
    copies: ClassVar[int] = 4

    @staticmethod
    def _dense(x: Array, w: Array) -> Array:
        """Project the last axis with the default Flax dense operation."""
        return jax.lax.dot_general(x, w, (((x.ndim - 1,), (0,)), ((), ())))

    @classmethod
    def match(cls, x: Array, w: Array) -> tuple[Array, ...]:
        """Find projections with identical operands.

        Args:
            x: Shared input features.
            w: Shared projection matrix.

        Returns:
            Projected features from each branch.
        """
        return tuple(ShareProjection._dense(x, w) for _ in range(cls.copies))

    @classmethod
    def run(cls, x: Array, w: Array) -> tuple[Array, ...]:
        """Compute one projection for all branches.

        Args:
            x: Shared input features.
            w: Shared projection matrix.

        Returns:
            One reference per branch to the projected features.
        """
        return (ShareProjection._dense(x, w),) * cls.copies
