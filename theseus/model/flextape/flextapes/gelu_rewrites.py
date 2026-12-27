"""Alternative ways to express the forward and backward operations of GELU."""

import jax
import jax.numpy as jnp
import numpy as np

from theseus.model.flextape import FlexTape

from .gelu import ReplayGELU


class ExplicitGELUCubic(FlexTape):
    r"""Write the cube in approximate GELU as two multiplications.

    JAX raises each input $x$ to the third power when it approximates
    GELU. This FlexTape computes the cube $q$ with two multiplications
    and uses it in the same formula for the output $y$.

    $$
    q = x^3 = x\cdot(x\cdot x),\qquad
    y = \frac{x}{2}\left(1+\tanh\!\left((x+0.044715q)\sqrt{\frac{2}{\pi}}\right)\right).
    $$

    The compiler can now combine the multiplications with neighboring
    arithmetic. It may already do this for the original power. JAX also
    differentiates the two multiplications separately, so rounding may
    change in both passes.

    References:
        [jax.nn.gelu](https://docs.jax.dev/en/latest/_autosummary/jax.nn.gelu.html)
        defines the original cubic expression.
    """

    match = staticmethod(ReplayGELU.match)

    @staticmethod
    def run(x: jax.Array) -> jax.Array:
        """Evaluate approximate GELU using x times x squared.

        Args:
            x: The input to GELU.

        Returns:
            The approximate GELU of each element. Multiplication order
            can change rounding in both the forward and backward passes.
        """
        x = x.astype(jnp.result_type(x, float))
        cubic = x * (x * x)
        scale = np.sqrt(2 / np.pi).astype(x.dtype)
        return x * (0.5 * (1 + jnp.tanh((x + 0.044715 * cubic) * scale)))


class SeparateGELUBackward(ReplayGELU):
    r"""Keep GELU's forward and backward calculations separate.

    For each input $x$, the GELU output $y$ and its derivative both need
    the same tanh result $t$. Even if the backward pass asks to compute
    $t$ again, the compiler can keep the original array to reuse it.

    $$
    t(x) = \tanh\!\left(\sqrt{\frac{2}{\pi}}(x+0.044715x^3)\right),
    \qquad y = \frac{x}{2}(1+t(x)).
    $$

    This FlexTape saves $x$ and passes it through an optimization barrier
    before differentiating GELU. The barrier leaves $x$ unchanged but stops
    the compiler from reusing $t$. The forward pass can release that array,
    and the backward pass evaluates tanh again. The rule supports only
    reverse-mode differentiation.

    References:
        [Barriers](https://docs.jax.dev/en/latest/_autosummary/jax.lax.optimization_barrier.html)
        prevent the compiler from reusing a common expression.
    """

    @staticmethod
    @jax.custom_vjp
    def run(x: jax.Array) -> jax.Array:
        """Evaluate GELU and save the input for a separate backward pass.

        Args:
            x: The input to approximate GELU.

        Returns:
            GELU applied to each element of x.
        """
        return jax.nn.gelu(x)

    @staticmethod
    def _backward(x: jax.Array, grad: jax.Array) -> tuple[jax.Array]:
        """Recompute the derivative from the saved input behind a barrier."""
        saved = jax.lax.optimization_barrier(x)  # type: ignore[no-untyped-call]
        return ReplayGELU._backward(saved, grad)


SeparateGELUBackward.run.defvjp(ReplayGELU._forward, SeparateGELUBackward._backward)
