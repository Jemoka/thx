"""Choose which parts of approximate GELU to keep for backpropagation."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from theseus.model.flextape import FlexTape

from .gelu import ReplayGELU


class RoundedGELU(FlexTape):
    r"""Recreate the rounding that occurs when JAX saves GELU intermediates.

    When JAX saves a BF16 array, each value rounds to fit in memory.
    Recomputing that array can let the compiler keep extra precision,
    which can change the gradient. This FlexTape repeats the rounding
    at the same points in the calculation.

    For BF16 inputs $x$, $R$ rounds its argument to BF16. For other types
    $R$ leaves it unchanged. GELU uses a scale $k$ and the tanh result $t$
    to estimate the normal cumulative probability $p$ and produce $y$.

    $$
    k = \sqrt{\frac{2}{\pi}},\qquad
    t = R\!\left(\tanh\!\left(k(x+0.044715x^3)\right)\right),\qquad
    p = R\!\left(\frac{1+t}{2}\right),\qquad y = xp.
    $$

    The forward pass saves only $x$. The backward pass recomputes $t$
    and $p$ along with the difference $s$ used to differentiate tanh and
    the slope $d$ of the cube.

    $$
    s = R(1-t),\qquad d = R(3x^2).
    $$

    Given the incoming gradient $g$ of the loss $L$, the backward pass
    uses $a$ and $b$ to differentiate tanh in the same order as JAX.

    $$
    a = \tfrac12(xg)s,\qquad b = k(a+at),\qquad
    \frac{\partial L}{\partial x} = (gp+b)+(0.044715b)d.
    $$

    This avoids keeping four arrays until backpropagation. The extra
    rounding can cost time on devices that already use BF16 for these
    operations. The rule supports only reverse-mode differentiation.

    References:
        [jax.nn.gelu](https://docs.jax.dev/en/latest/_autosummary/jax.nn.gelu.html)
        defines the approximation. The explicit rounding is specific to this rule.
    """

    match = staticmethod(ReplayGELU.match)

    @staticmethod
    def run(x: jax.Array) -> jax.Array:
        """Apply GELU and recreate BF16 rounding during backpropagation.

        Args:
            x: The input to approximate GELU.

        Returns:
            The result of applying GELU to each element of x.
        """
        return RoundedGELU._gelu((), x)

    @staticmethod
    def _round(x: jax.Array) -> jax.Array:
        """Round BF16 values where saving and reloading them would have rounded them."""
        if x.dtype == jnp.bfloat16:
            return jax.lax.reduce_precision(x.astype(jnp.float32), 8, 7).astype(x.dtype)
        return x

    @staticmethod
    def _terms(x: jax.Array) -> dict[str, jax.Array]:
        """Recreate the four arrays used in JAX's approximate GELU derivative."""
        scale = np.sqrt(2 / np.pi).astype(x.dtype)
        t = RoundedGELU._round(jnp.tanh(scale * (x + 0.044715 * x**3)))
        return {
            "tanh": t,
            "complement": RoundedGELU._round(1 - t),
            "cubic": RoundedGELU._round(3 * x**2),
            "cdf": RoundedGELU._round(0.5 * (1 + t)),
        }

    @staticmethod
    @partial(jax.custom_vjp, nondiff_argnums=(0,))
    def _gelu(keep: tuple[str, ...], x: jax.Array) -> jax.Array:
        """Keep the original GELU expression for calls without gradients."""
        return jax.nn.gelu(x)

    @staticmethod
    def _forward(
        keep: tuple[str, ...], x: jax.Array
    ) -> tuple[jax.Array, tuple[jax.Array, dict[str, jax.Array]]]:
        """Multiply x by the approximate normal CDF and save the requested terms."""
        terms = RoundedGELU._terms(x)
        return x * terms["cdf"], (x, {key: terms[key] for key in keep})

    @staticmethod
    def _backward(
        keep: tuple[str, ...],
        saved: tuple[jax.Array, dict[str, jax.Array]],
        grad: jax.Array,
    ) -> tuple[jax.Array]:
        """Use the saved terms in JAX's order of operations to preserve rounding."""
        x, stored = saved
        terms = RoundedGELU._terms(x)
        terms.update(stored)
        # JAX differentiates tanh as a + a*t, where a already includes (1-t).
        a = 0.5 * (x * grad) * terms["complement"]
        b = np.sqrt(2 / np.pi).astype(x.dtype) * (a + a * terms["tanh"])
        return ((grad * terms["cdf"] + b) + (0.044715 * b) * terms["cubic"],)


RoundedGELU._gelu.defvjp(RoundedGELU._forward, RoundedGELU._backward)


class SaveGELUTanh(RoundedGELU):
    r"""Save the output of tanh for the derivative of GELU.

    For each input $x$, GELU applies tanh to $u$ and uses its result $t$
    to produce $y$. Both factors in the derivative of tanh depend on $t$.

    $$
    u = \sqrt{\frac{2}{\pi}}(x+0.044715x^3),\qquad t = \tanh(u),
    \qquad y = \frac{x}{2}(1+t),\qquad \frac{dt}{du} = (1-t)(1+t).
    $$

    This FlexTape saves $x$ and $t$. The backward pass can read $t$
    directly for the second factor, $1+t$. It still recomputes the first
    factor, $1-t$, so it may evaluate tanh again. Saving $t$ costs one
    extra array the size of $x$ compared with ``RoundedGELU``.

    References:
        ``RoundedGELU`` defines the BF16 rounding and reverse-mode derivative.
        [Selective checkpointing](https://pytorch.org/blog/activation-checkpointing-techniques/)
        explains the choice between saving and recomputing individual results.
    """

    @staticmethod
    def run(x: jax.Array) -> jax.Array:
        """Keep the tanh output alongside x.

        Args:
            x: The input to approximate GELU.

        Returns:
            GELU applied to each element of x.
        """
        return RoundedGELU._gelu(("tanh",), x)


class SaveGELUCubicDerivative(RoundedGELU):
    r"""Save the slope of the cubic term inside GELU.

    GELU cubes each input $x$ when it computes the argument $u$ of tanh.
    The backward pass needs the slope $d$ of that cube to differentiate $u$.

    $$
    u = \sqrt{\frac{2}{\pi}}(x+0.044715x^3),\qquad
    d = \frac{d}{dx}x^3 = 3x^2,\qquad
    \frac{du}{dx} = \sqrt{\frac{2}{\pi}}(1+0.044715d).
    $$

    This FlexTape computes $d$ during the forward pass and saves it
    alongside $x$. The backward pass can skip squaring $x$ for the slope,
    though it still needs the cube to recompute tanh. Saving $d$ costs one
    extra array the size of $x$ compared with ``RoundedGELU``.

    References:
        ``RoundedGELU`` defines the BF16 rounding and reverse-mode derivative.
        [Selective checkpointing](https://pytorch.org/blog/activation-checkpointing-techniques/)
        explains why saving a single intermediate result can be useful.
    """

    @staticmethod
    def run(x: jax.Array) -> jax.Array:
        """Keep the slope of x cubed alongside x.

        Args:
            x: The input to approximate GELU.

        Returns:
            GELU applied to each element of x.
        """
        return RoundedGELU._gelu(("cubic",), x)


class SaveGELUCDF(RoundedGELU):
    r"""Save the multiplier that turns the input into GELU's output.

    GELU multiplies each input $x$ by an estimate $p$ of the standard
    normal cumulative probability to produce $y$. Both factors depend on
    $x$. When the gradient $g$ of the loss $L$ arrives, the product rule
    gives one contribution from each factor.

    $$
    p = \frac{1+\tanh\!\left(\sqrt{2/\pi}(x+0.044715x^3)\right)}{2},
    \qquad y = xp,\qquad
    \frac{\partial L}{\partial x} = gp+gx\frac{dp}{dx}.
    $$

    This FlexTape saves $p$ alongside $x$, so the backward pass can
    compute $gp$ with one multiplication. It still recomputes the tanh
    terms needed to differentiate $p$. Keeping $p$ costs one extra array
    the size of $x$ compared with ``RoundedGELU``.

    References:
        ``RoundedGELU`` defines the BF16 rounding and reverse-mode derivative.
        [Selective checkpointing](https://pytorch.org/blog/activation-checkpointing-techniques/)
        describes how to choose which results to keep for backpropagation.
    """

    @staticmethod
    def run(x: jax.Array) -> jax.Array:
        """Keep the cumulative probability alongside x.

        Args:
            x: The input to approximate GELU.

        Returns:
            GELU applied to each element of x.
        """
        return RoundedGELU._gelu(("cdf",), x)


class SaveGELUTanhCDF(RoundedGELU):
    r"""Save both the tanh output and the multiplier used by GELU.

    GELU uses the tanh result $t$ to estimate the normal cumulative
    probability $p$. Multiplying $x$ by $p$ gives the output $y$.

    $$
    t = \tanh\!\left(\sqrt{\frac{2}{\pi}}(x+0.044715x^3)\right),
    \qquad p = \frac{1+t}{2},\qquad y = xp.
    $$

    JAX can keep four arrays in addition to $x$. This FlexTape keeps
    only $t$ and $p$ alongside $x$. The backward pass uses $p$ to
    differentiate the product and $t$ to differentiate tanh. It recomputes
    the difference $s$ and the slope $d$ of the cube.

    $$
    s = 1-t,\qquad d = 3x^2.
    $$

    This can release two arrays the size of $x$ after the forward pass.
    Computing $s$ can still require another evaluation of tanh.

    References:
        ``RoundedGELU`` defines the BF16 rounding and reverse-mode derivative.
        [Selective checkpointing](https://pytorch.org/blog/activation-checkpointing-techniques/)
        describes how to retain some results while recomputing others.
    """

    @staticmethod
    def run(x: jax.Array) -> jax.Array:
        """Keep both the tanh output and the cumulative probability.

        Args:
            x: The input to approximate GELU.

        Returns:
            GELU applied to each element of x.
        """
        return RoundedGELU._gelu(("tanh", "cdf"), x)
