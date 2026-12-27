"""Combine two projections that use the same weight matrix."""

from collections.abc import Iterable, Mapping
from functools import partial
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
from jax.extend import core

from theseus.model.flextape import FlexTape

Array = jax.Array
Pair = tuple[Array, Array]


class JoinInputGradients(FlexTape):
    r"""Compute the input gradients of two projections in one multiplication.

    Two branches multiply different input rows $X$ and $Y$ by the same
    weight matrix $W$. The backward pass receives $G$ and $H$, the
    gradients of loss $L$ at the two outputs. Normally each branch
    multiplies its own gradient by the transpose of $W$.

    $$
    \begin{bmatrix}\nabla_X L\\ \nabla_Y L\end{bmatrix}
    = \begin{bmatrix}G\\ H\end{bmatrix} W^\top,
    \qquad \nabla_W L = X^\top G + Y^\top H.
    $$

    This FlexTape stacks $G$ above $H$, multiplies once and gives each
    branch its own rows of the result. The forward pass stays the same,
    and JAX still computes each branch's contribution to the weight
    gradient separately. Stacking the rows can require a copy. The custom
    backward pass supports reverse-mode differentiation only.

    References:
        [NVIDIA's grouped GEMM note](https://developer.nvidia.com/blog/?p=83888)
        explains why grouping products can save launches. Here both products
        use the same matrix, so stacking rows suffices.
        [jax.custom_vjp](https://docs.jax.dev/en/latest/_autosummary/jax.custom_vjp.html)
        documents the restriction on forward-mode differentiation.
    """

    join_forward: ClassVar[bool] = False
    join_weight: ClassVar[bool] = False

    @staticmethod
    def _joined(rows: Pair, w: Array) -> Pair:
        """Multiply both groups of rows at once, then separate their outputs."""
        x, y = rows
        if x.ndim == 1:
            z = jnp.stack(rows) @ w
            return z[0], z[1]
        z = jnp.concatenate((x, y)) @ w
        return z[: x.shape[0]], z[x.shape[0] :]

    @staticmethod
    @partial(jax.custom_vjp, nondiff_argnums=(3, 4))
    def _project(x: Array, y: Array, w: Array, forward: bool, weight: bool) -> Pair:
        """Optionally combine the two forward products."""
        return JoinInputGradients._joined((x, y), w) if forward else (x @ w, y @ w)

    @staticmethod
    def _forward(
        x: Array, y: Array, w: Array, forward: bool, weight: bool
    ) -> tuple[Pair, tuple[Pair, Array]]:
        """Keep the two original inputs for the weight gradient."""
        return JoinInputGradients._project(x, y, w, forward, weight), ((x, y), w)

    @staticmethod
    def _backward(
        forward: bool, weight: bool, saved: tuple[Pair, Array], grads: Pair
    ) -> tuple[Array, Array, Array]:
        """Compute both input gradients at once and optionally combine the weight reductions."""
        inputs, w = saved
        dx, dy = JoinInputGradients._joined(grads, w.T)
        if weight:
            join = jnp.stack if inputs[0].ndim == 1 else jnp.concatenate
            dw = jnp.einsum("...i,...j->ij", join(inputs), join(grads))
        else:
            dw = jnp.einsum("...i,...j->ij", inputs[0], grads[0])
            dw += jnp.einsum("...i,...j->ij", inputs[1], grads[1])
        return dx, dy, dw

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Try matching pairs of projections with the same input shape.

        Args:
            producers: Maps each result to the operation that produced it.

        Yields:
            Two compatible inputs and their common matrix.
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
                    yield x, x, w

    @staticmethod
    def match(x: Array, y: Array, w: Array) -> Pair:
        """Find two projections that read the same weights.

        Args:
            x: First group of input rows.
            y: Second group of input rows.
            w: Matrix shared by both projections.

        Returns:
            Both groups of projected rows.
        """
        return x @ w, y @ w

    @classmethod
    def run(cls, x: Array, y: Array, w: Array) -> Pair:
        """Group the selected products across branches.

        Args:
            x: First group of input rows.
            y: Second group of input rows.
            w: Matrix shared by both projections.

        Returns:
            Both projections in their original order.
        """
        return JoinInputGradients._project(x, y, w, cls.join_forward, cls.join_weight)


JoinInputGradients._project.defvjp(
    JoinInputGradients._forward, JoinInputGradients._backward
)


class JoinForwardAndInputs(JoinInputGradients):
    r"""Group the forward products and the two input gradients.

    Two branches apply the same weights $W$ to input rows $X$ and $Y$.
    This FlexTape places the rows of $X$ above those of $Y$ so that
    one multiplication produces both outputs $U$ and $V$. The backward
    pass stacks $G$ and $H$, the gradients of the loss $L$ at those
    outputs, in the same order.

    $$
    \begin{bmatrix}U\\V\end{bmatrix}
    = \begin{bmatrix}X\\Y\end{bmatrix}W,
    \qquad
    \begin{bmatrix}\nabla_X L\\\nabla_Y L\end{bmatrix}
    = \begin{bmatrix}G\\H\end{bmatrix}W^\top.
    $$

    Each pass uses one larger multiplication in place of two smaller
    ones. The rule splits the result so each branch still receives its
    own rows. Joining the rows can cost extra storage. The two branches
    still contribute separately to the weight gradient.

    References:
        [NVIDIA's grouped GEMM note](https://developer.nvidia.com/blog/?p=83888)
        motivates grouping the products. This rule uses a shared matrix
        and concatenates the other operands in JAX.
    """

    join_forward = True


class JoinInputsAndWeights(JoinInputGradients):
    r"""Compute the shared weight gradient in one reduction.

    Two branches project their inputs $X$ and $Y$ separately with the
    same weights $W$. The backward pass receives $G$ and $H$, the
    gradients of loss $L$ at those outputs. JAX normally computes a
    weight gradient as large as $W$ for each branch, then adds them.

    $$
    \begin{aligned}
    A &= \begin{bmatrix}X\\Y\end{bmatrix},
    & B &= \begin{bmatrix}G\\H\end{bmatrix},\\
    \nabla_W L &= A^\top B = X^\top G + Y^\top H,
    & \nabla_A L &= BW^\top.
    \end{aligned}
    $$

    This FlexTape stacks the inputs into $A$ and the output gradients
    into $B$. One multiplication sums the contributions of both branches
    to the weight gradient. A second gives both input gradients, which
    the rule splits by branch. This avoids adding two large matrices,
    but summing the contributions in a different order can change rounding.

    References:
        [NVIDIA's grouped GEMM note](https://developer.nvidia.com/blog/?p=83888)
        discusses grouping independent products. This rule also uses the
        fact that both branches contribute to the same weight gradient.
    """

    join_weight = True


class JoinAllProducts(JoinInputsAndWeights):
    r"""Group both branches for all three matrix products.

    Each branch normally performs three multiplications. One computes
    the output, one computes the input gradient and one computes the
    weight gradient. When both branches use the same weights $W$, this
    FlexTape stacks their input rows into $A$ and computes both outputs
    in $Z$. The backward pass stacks the gradients of loss $L$ at the
    two outputs into $B$ in the same order.

    $$
    Z = AW,\qquad \nabla_A L = BW^\top,\qquad \nabla_W L = A^\top B.
    $$

    The two branches now share three multiplications.
    Each branch receives its own rows of the output and input gradient.
    The weight gradient already includes both branches. Stacking the rows
    can require extra memory and the combined sum can round differently.

    References:
        [NVIDIA's grouped GEMM note](https://developer.nvidia.com/blog/?p=83888)
        motivates grouping products to reduce launches. This rule joins
        rows for all three products using ordinary matrix multiplication.
    """

    join_forward = True
