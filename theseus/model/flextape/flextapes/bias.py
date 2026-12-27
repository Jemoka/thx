"""Alternative reverse-mode derivatives for the learned bias in a Dense layer."""

import math
from collections.abc import Iterable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax.extend import core

from theseus.model.flextape import FlexTape


class BiasedDense(FlexTape):
    r"""Recognize the weight matrix and learned bias of a Flax Dense layer.

    A Dense layer computes each output feature from all the input features.
    Row $t$ of $X$ holds the features of one token. Column $j$ of the weight
    matrix $W$ tells the layer how much each input feature $i$ contributes
    to output $Y_{tj}$. Every token gets the same learned offset $b_j$.

    $$
    Y_{tj} = \sum_i X_{ti} W_{ij} + b_j.
    $$

    Because every token uses the same bias, every token contributes to
    its gradient. The rules below change how JAX adds those contributions
    during the backward pass. Both keep the forward calculation unchanged.

    References:
        ``flax.linen.Dense`` multiplies along the last input axis and
        broadcasts its bias over the remaining axes.
    """

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Avoid tracing unrelated triples of input shapes.

        Args:
            producers: Maps each result to the operation that produced it.

        Yields:
            The input, weight matrix and bias of each candidate Dense layer.
        """
        for eq in producers.values():
            if eq.primitive is not jax.lax.add_p:
                continue
            output, offset = eq.invars
            if not isinstance(output, core.Var) or not isinstance(offset, core.Var):
                continue
            dot = producers.get(output)
            if dot is None or dot.primitive is not jax.lax.dot_general_p:
                continue
            reshape = producers.get(offset)
            if reshape is not None and reshape.primitive is jax.lax.reshape_p:
                offset = reshape.invars[0]
            x, w = (v.aval for v in dot.invars[:2])
            b = offset.aval
            if (
                isinstance(x, jax.core.ShapedArray)
                and isinstance(w, jax.core.ShapedArray)
                and isinstance(b, jax.core.ShapedArray)
                and x.ndim >= 1
                and w.ndim == 2
                and x.shape[-1] == w.shape[0]
                and b.shape == (w.shape[1],)
                and x.dtype == w.dtype == b.dtype
                and jnp.issubdtype(x.dtype, jnp.floating)
            ):
                yield x, w, b

    @staticmethod
    def _product(x: jax.Array, w: jax.Array) -> jax.Array:
        """Apply the Dense kernel along the last axis."""
        return jax.lax.dot_general(x, w, (((x.ndim - 1,), (0,)), ((), ())))

    @staticmethod
    def _offset(x: jax.Array, bias: jax.Array) -> jax.Array:
        """Broadcast a single learned vector over all input rows."""
        return x + bias.reshape((1,) * (x.ndim - 1) + bias.shape)

    @staticmethod
    def match(x: jax.Array, w: jax.Array, bias: jax.Array) -> jax.Array:
        """Apply a Dense layer using the same operations as Flax.

        Args:
            x: Input features with the feature axis last.
            w: A matrix with one column per output feature.
            bias: One offset per output feature.

        Returns:
            The projected features after adding the bias.
        """
        return BiasedDense._offset(BiasedDense._product(x, w), bias)


class FlatBiasGradient(BiasedDense):
    r"""Sum the bias gradient over all tokens in one reduction.

    Every output token uses the same bias vector $b$. If the loss is $L$,
    each token contributes to the gradient of every bias entry $b_j$.
    The layer may group tokens by batch and sequence position. This FlexTape
    combines those axes into $T$ rows, one per token. Row $t$ of $G$ holds
    the derivatives of $L$ with respect to that token's output features.

    $$
    \frac{\partial L}{\partial b_j} = \sum_{t=1}^{T} G_{tj}.
    $$

    The compiler can now sum each column of $G$ in one operation without
    separately summing over positions and batches. JAX still computes
    the input and weight gradients using its usual matrix derivatives.

    Warning:
        Summing in at least float32 before casting back can change rounding.
        This custom backward pass does not support forward-mode differentiation.

    References:
        ``flax.linen.Dense`` supplies the shared bias addition. Flattening
        the gradient before summation is specific to this rule.
    """

    @staticmethod
    def run(x: jax.Array, w: jax.Array, bias: jax.Array) -> jax.Array:
        """Change only the backward pass of the bias addition.

        Args:
            x: Input features with the feature axis last.
            w: A matrix with one column per output feature.
            bias: One offset per output feature.

        Returns:
            The projected features after adding the bias.
        """
        return FlatBiasGradient._add(FlatBiasGradient._product(x, w), bias)

    @staticmethod
    @jax.custom_vjp
    def _add(x: jax.Array, bias: jax.Array) -> jax.Array:
        """Keep the matrix multiplication outside the custom derivative."""
        return FlatBiasGradient._offset(x, bias)

    @staticmethod
    def _forward(x: jax.Array, bias: jax.Array) -> tuple[jax.Array, None]:
        """The derivative of addition needs neither input."""
        return FlatBiasGradient._offset(x, bias), None

    @staticmethod
    def _backward(saved: None, grad: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Combine every axis except the feature axis before summing."""
        rows = grad.reshape(math.prod(grad.shape[:-1]), grad.shape[-1])
        total = rows.sum(0, dtype=jnp.promote_types(grad.dtype, jnp.float32))
        return grad, total.astype(grad.dtype)


FlatBiasGradient._add.defvjp(FlatBiasGradient._forward, FlatBiasGradient._backward)


class JointBiasGradient(BiasedDense):
    r"""Compute the weight and bias gradients in one matrix multiplication.

    The inputs $X$ and output gradients $G$ each have one row per token.
    The backward pass can read $G$ twice. It multiplies the transpose
    of $X$ by $G$ to get the gradient of the loss $L$ with respect to the
    weights $W$. It also sums the rows of $G$ to get the bias gradient.

    This FlexTape appends a block $U$ of eight columns of ones to $X$.
    Each new column becomes a row of ones after transposition. Multiplying
    that row by $G$ sums the contributions from all tokens.

    $$
    [X \mid U]^\top G =
    \begin{bmatrix}
    X^\top G \\
    U^\top G
    \end{bmatrix}
    =
    \begin{bmatrix}
    \nabla_W L \\
    \mathbf{1}_{8} (\nabla_b L)^\top
    \end{bmatrix}.
    $$

    The first rows of the product give the weight gradient. The final
    eight rows each give the gradient of the bias $b$, so the rule keeps
    the last one. Adding eight columns keeps the width divisible by
    eight if it was before. Padding $X$ and computing seven extra copies
    can outweigh the benefit of saving a second read of $G$.

    Warning:
        The larger product can change rounding. This custom backward pass
        does not support forward-mode differentiation.

    References:
        [cuBLAS](https://docs.nvidia.com/cuda/cublas/index.html) describes
        ``CUBLASLT_EPILOGUE_BGRADB``, which sums a matrix operand during
        multiplication. This rule uses columns of ones to express the same
        reduction in JAX.
    """

    @staticmethod
    @jax.custom_vjp
    def run(x: jax.Array, w: jax.Array, bias: jax.Array) -> jax.Array:
        """Keep the forward projection unchanged and combine its parameter gradients.

        Args:
            x: Input features with the feature axis last.
            w: A matrix with one column per output feature.
            bias: One offset per output feature.

        Returns:
            The projected features after adding the bias.
        """
        return JointBiasGradient.match(x, w, bias)

    @staticmethod
    def _forward(
        x: jax.Array, w: jax.Array, bias: jax.Array
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        """Save the inputs needed for the two matrix products in reverse mode."""
        return JointBiasGradient.match(x, w, bias), (x, w)

    @staticmethod
    def _backward(
        saved: tuple[jax.Array, jax.Array], grad: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Extend the input by eight columns to preserve eight-element alignment."""
        x, w = saved
        rows = x.reshape(math.prod(x.shape[:-1]), w.shape[0])
        dy = grad.reshape(rows.shape[0], w.shape[1])
        ones = jnp.ones((rows.shape[0], 8), x.dtype)
        update = jnp.concatenate((rows, ones), axis=1).T @ dy
        return (dy @ w.T).reshape(x.shape), update[:-8], update[-1]


JointBiasGradient.run.defvjp(JointBiasGradient._forward, JointBiasGradient._backward)
