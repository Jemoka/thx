"""Recompute GELU intermediates during backpropagation."""

import jax

from theseus.model.flextape import FlexTape
from theseus.registry import flextape


@flextape("replay_gelu")
class ReplayGELU(FlexTape):
    r"""Save only the input to GELU for the backward pass.

    GELU scales each input $x$ by the probability $p$ that a standard
    normal variable falls below $x$. JAX uses the hyperbolic tangent $t$
    to approximate that probability and produce the output $y$.

    $$
    t = \tanh\!\left(\sqrt{\frac{2}{\pi}}(x + 0.044715x^3)\right),
    \qquad p = \frac{1+t}{2}, \qquad y = xp.
    $$

    JAX can keep four arrays as large as $x$ until the backward pass.
    They contain the slope of the cube, two terms used to differentiate
    tanh, and the probability estimate.

    $$
    3x^2,\qquad t,\qquad 1-t,\qquad p
    $$

    This FlexTape saves only $x$. During backpropagation, ``jax.vjp``
    recomputes the four arrays from $x$ and uses them to calculate the
    input gradient. This can save memory at the cost of evaluating tanh again.

    Warning:
        If this FlexTape rewrites GELU, applying ``jax.jvp`` raises a
        ``TypeError`` because ``jax.custom_vjp`` defines only a reverse-mode
        derivative. For forward-mode derivatives, use ``hole(jax.nn.gelu(x))``
        to keep FlexTape from replacing GELU.

    References:
        [jax.nn.gelu](https://docs.jax.dev/en/latest/_autosummary/jax.nn.gelu.html)
        defines the approximation.
        [JAX gradient checkpointing](https://docs.jax.dev/en/latest/gradient-checkpointing.html)
        explains why recomputing values can save memory.
    """

    @staticmethod
    def match(x: jax.Array) -> jax.Array:
        """Find the default tanh approximation to GELU.

        Args:
            x: The array passed to ``jax.nn.gelu(x)``.

        Returns:
            GELU applied to each element of x.
        """
        return jax.nn.gelu(x)

    @staticmethod
    @jax.custom_vjp
    def run(x: jax.Array) -> jax.Array:
        """Compute GELU and save only x for backpropagation.

        Args:
            x: The input to GELU.

        Returns:
            The result of ``jax.nn.gelu(x)`` with the same shape as x.
        """
        return jax.nn.gelu(x)

    @staticmethod
    def _forward(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Return GELU and keep its input for the backward pass."""
        return jax.nn.gelu(x), x

    @staticmethod
    def _backward(x: jax.Array, grad: jax.Array) -> tuple[jax.Array]:
        """Recompute the GELU intermediates and apply the incoming gradient."""
        _, pullback = jax.vjp(jax.nn.gelu, x)
        return (pullback(grad)[0],)


ReplayGELU.run.defvjp(ReplayGELU._forward, ReplayGELU._backward)
