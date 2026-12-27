"""Save the slope of the error-function form of GELU."""

import jax
import jax.numpy as jnp

from theseus.model.flextape import FlexTape


class SaveErfGELUSlope(FlexTape):
    r"""Compute the slope of the error-function form of GELU in advance.

    NeoX computes GELU with the error function. JAX can keep the input
    and several intermediate results to differentiate this expression.
    Each output $y$ depends on just one input $x$, so increasing every
    input at unit rate gives each output's own slope $s$.

    $$
    y = \frac{x}{2}\left(1+\operatorname{erf}\!\left(\frac{x}{\sqrt{2}}\right)\right),
    \qquad s = \frac{dy}{dx}.
    $$

    This FlexTape uses ``jax.jvp`` with an array of ones to compute those
    slopes alongside the outputs. It saves only the slopes. When the
    gradient of the loss $L$ arrives, the backward pass needs just one
    multiplication per input.

    $$
    \frac{\partial L}{\partial x} = s\,\frac{\partial L}{\partial y}.
    $$

    Warning:
        Rounding the slope before multiplication can change low-precision
        gradients. This rule supports reverse-mode derivatives only.

    References:
        ``theseus.model.layers.mlp.NeoXMLP.__call__`` uses this form of GELU.
    """

    @staticmethod
    def match(x: jax.Array) -> jax.Array:
        """Find the explicit error function used in NeoX's GELU.

        Args:
            x: The input to GELU.

        Returns:
            Each input times the standard normal cumulative probability.
        """
        return x * (jax.lax.erf(x / jnp.sqrt(2.0)) + 1) / 2

    @staticmethod
    @jax.custom_vjp
    def run(x: jax.Array) -> jax.Array:
        """Evaluate GELU and retain its slope during training.

        Args:
            x: The input to GELU.

        Returns:
            The error-function form of GELU applied to x.
        """
        return SaveErfGELUSlope.match(x)

    @staticmethod
    def _forward(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Compute the value and slope together using the original formula."""
        return jax.jvp(SaveErfGELUSlope.match, (x,), (jnp.ones_like(x),))

    @staticmethod
    def _backward(slope: jax.Array, grad: jax.Array) -> tuple[jax.Array]:
        """Scale each incoming gradient by its saved slope."""
        return (slope * grad,)


SaveErfGELUSlope.run.defvjp(SaveErfGELUSlope._forward, SaveErfGELUSlope._backward)
