"""Recreate the input to the output projection after a squared ReLU."""

from math import prod

import jax

from theseus.model.flextape import FlexTape

Pair = tuple[jax.Array, jax.Array]


class PowerDown(FlexTape):
    r"""Keep the input of squared ReLU and the projection matrix.

    Each row of $X$ holds one token's features. Squared ReLU sets negative
    values to zero and squares the rest. A matrix $W$ projects the resulting
    features $H$ to the output $Y$.

    $$
    H_{ij} = \max(X_{ij},0)^2, \qquad Y = H W
    $$

    The backward pass needs $H$ for the gradient of $W$ and $X$ for the
    slope of squared ReLU. Bars denote loss gradients.

    $$
    \bar W = H^\top \bar Y, \qquad
    \bar X_{ij} =
    \begin{cases}
    2 X_{ij} (\bar Y W^\top)_{ij} & X_{ij} > 0, \\
    0 & X_{ij} \le 0.
    \end{cases}
    $$

    This rule saves $X$ and $W$. It repeats the inexpensive squaring of
    positive values during the backward pass so JAX can release $H$ earlier.
    It uses JAX's ReLU derivative, which is zero at the origin. The rule
    supports reverse mode only.

    References:
        [Primer](https://arxiv.org/abs/2109.08668) describes the squared
        ReLU in a Transformer feed-forward layer.
        [Activation checkpointing](https://pytorch.org/blog/activation-checkpointing-techniques/)
        explains why one might replay pointwise operations while keeping
        the results of matrix products.
    """

    @staticmethod
    def match(x: jax.Array, w: jax.Array) -> jax.Array:
        """Find a squared ReLU followed by matrix multiplication.

        Args:
            x: Input to the activation.
            w: Matrix that projects the activated features.

        Returns:
            The projected values.
        """
        if w.ndim != 2 or x.dtype != w.dtype:
            raise ValueError("The projection needs a matrix of the activation dtype.")
        return PowerDown._activate(x) @ w

    @staticmethod
    def _activate(x: jax.Array) -> jax.Array:
        """Square the positive part of each input."""
        return jax.nn.relu(x) ** 2

    @staticmethod
    @jax.custom_vjp
    def run(x: jax.Array, w: jax.Array) -> jax.Array:
        """Project the squared positive values and save the original inputs.

        Args:
            x: Input to the activation.
            w: Projection matrix.

        Returns:
            ``relu(x)**2 @ w``.
        """
        return PowerDown.match(x, w)

    @staticmethod
    def _forward(x: jax.Array, w: jax.Array) -> tuple[jax.Array, Pair]:
        """Keep the unactivated input and the projection matrix."""
        return PowerDown.match(x, w), (x, w)

    @staticmethod
    def _backward(saved: Pair, grad: jax.Array) -> Pair:
        """Recompute squared ReLU and sum the matrix gradients over tokens."""
        x, w = saved
        h, pull = jax.vjp(PowerDown._activate, x)
        rows = prod(h.shape[:-1])
        dw = h.reshape(rows, h.shape[-1]).T @ grad.reshape(rows, grad.shape[-1])
        return pull(grad @ w.T)[0], dw


PowerDown.run.defvjp(PowerDown._forward, PowerDown._backward)
