"""Example FlexTape rule for squared ReLU."""

import jax
import jax.numpy as jnp

from theseus.model.flextape import FlexTape


# Benchmarks showed no consistent throughput gain. Opt in with
# @slap(tapes=[SquaredReLU]) to try it on your workload.
# @flextape("squared_relu")
class SquaredReLU(FlexTape):
    r"""Reuse the output of ReLU to differentiate squared ReLU.

    ReLU replaces negative inputs with zero. Squaring its result $r$
    gives the output $y$. The slope of $y$ is twice the input $x$ for
    positive inputs and zero for negative inputs. At zero the slopes
    from both sides agree.

    $$
    r = \max(x,0),\qquad y = r^2,\qquad \frac{dy}{dx} = 2r.
    $$

    JAX can check the sign of $x$ again when differentiating ReLU.
    This FlexTape saves $r$ before squaring it. When the gradient of the
    loss $L$ arrives, the backward pass doubles $r$ to get the slope
    without another sign check.

    $$
    \frac{\partial L}{\partial x} = (2r)\frac{\partial L}{\partial y}.
    $$

    References:
        [Primer](https://arxiv.org/abs/2109.08668) uses squared ReLU
        in transformer layers.
    """

    NICE = 0  # Higher values run later.

    @staticmethod
    def match(x: jax.Array) -> jax.Array:
        """Find a ReLU followed by a square.

        Args:
            x: The input to ReLU.

        Returns:
            The square of each positive input and zero elsewhere.
        """
        return jnp.square(jax.nn.relu(x))

    @staticmethod
    @jax.custom_vjp
    def run(x: jax.Array) -> jax.Array:
        """Compute squared ReLU with a custom reverse-mode derivative.

        Args:
            x: The input to ReLU.

        Returns:
            The square of each positive input and zero elsewhere.
        """
        return SquaredReLU._forward(x)[0]

    @staticmethod
    def _forward(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Return squared ReLU and save the unsquared value for the backward pass."""
        positive = jax.nn.relu(x)
        return jnp.square(positive), positive

    @staticmethod
    def _backward(positive: jax.Array, grad: jax.Array) -> tuple[jax.Array]:
        """Multiply the incoming gradient by the slope of squared ReLU."""
        return ((2 * positive) * grad,)


SquaredReLU.run.defvjp(SquaredReLU._forward, SquaredReLU._backward)
