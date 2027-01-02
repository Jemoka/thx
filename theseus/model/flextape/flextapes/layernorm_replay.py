"""Choose which LayerNorm intermediates to recompute during reverse mode.

These alternatives use custom reverse passes and do not support jax.jvp.
"""

import jax
import jax.numpy as jnp

from theseus.jit import jit

from .layernorm_shared import LayerNormPattern


class ReplayLayerNorm(LayerNormPattern):
    r"""Keep only the input and repeat LayerNorm during backward.

    JAX can keep a full row of centered features until the backward pass.
    This rule saves only the original row $x$. The function $f$ below
    normalizes it, and $J_f(x)$ describes how each output feature changes
    with each input feature.

    $$
    f(x)=\frac{x-\operatorname{mean}(x)}
    {\sqrt{\operatorname{var}(x)+10^{-5}}},\qquad
    \nabla_x L=J_f(x)^\top g .
    $$

    Here $g$ is the gradient of the loss $L$ with respect to the normalized
    row. When the backward pass needs the input gradient, ``jax.vjp``
    runs $f$ again and applies its derivative to $g$. Computing the mean
    and variance twice saves the memory that the centered rows would occupy.

    References:
        [Korthikanti et al.](https://arxiv.org/abs/2205.05198) describe selective
        recomputation of activations in transformer training.
    """

    @staticmethod
    @jax.custom_vjp
    def run(x: jax.Array) -> jax.Array:
        """Recompute both row statistics when a gradient is requested.

        Args:
            x: Rows of features.

        Returns:
            The original normalized rows.
        """
        return LayerNormPattern.match(x)

    @staticmethod
    def _forward(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Keep only the original rows alive across the forward pass."""
        return LayerNormPattern.match(x), x

    @staticmethod
    def _backward(x: jax.Array, grad: jax.Array) -> tuple[jax.Array]:
        """Replay the source expression and apply its ordinary derivative."""
        _, back = jax.vjp(LayerNormPattern.match, x)
        return (back(grad)[0],)


ReplayLayerNorm.run.defvjp(ReplayLayerNorm._forward, ReplayLayerNorm._backward)


class DeferredSquare(LayerNormPattern):
    r"""Delay forming the derivative of the square inside the variance.

    LayerNorm subtracts the mean of each row $x$ to get the centered
    features $c$. It also squares those features to compute the variance.
    Here $q_i$ is the square of feature $c_i$, and a bar denotes a row mean.

    $$
    c=x-\bar x,\qquad q_i=c_i^2,\qquad
    y=\frac{c}{\sqrt{\bar q+10^{-5}}},\qquad
    \frac{\partial q_i}{\partial c_i}=2c_i .
    $$

    JAX already needs $c$ in the backward pass to differentiate the
    division. It can also keep a second array, $2c$, to differentiate
    the square. This rule changes only the derivative of the square.
    It lets XLA reuse $c$ and doubles each value when the backward
    pass needs it.

    The variance stays in a separate JAX call so JAX finishes computing
    its gradient before adding the contribution from the numerator.

    References:
        [Yu and He on fusion-aware checkpointing](https://proceedings.mlsys.org/paper_files/paper/2023/file/8a27bb69950c0b46cdb36d10e5514cc8-Paper-mlsys2023.pdf)
        explain when recomputing a pointwise operation can avoid storing its result.
    """

    @staticmethod
    def run(x: jax.Array) -> jax.Array:
        """Keep separate mean expressions for the numerator and variance.

        Args:
            x: Rows of features.

        Returns:
            The normalized rows, with the same shape as the input.
        """
        mean = LayerNormPattern._mean(x)
        variance = DeferredSquare._variance(x)
        return (x - mean) / jnp.sqrt(variance + 1e-5)

    @staticmethod
    @jax.custom_vjp
    def _square(x: jax.Array) -> jax.Array:
        """Keep x in place of the derivative 2x."""
        return jnp.square(x)

    @staticmethod
    def _square_forward(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Save the same centered values used by the numerator."""
        return jnp.square(x), x

    @staticmethod
    def _square_backward(x: jax.Array, grad: jax.Array) -> tuple[jax.Array]:
        """Form the derivative of the square just before multiplying by it."""
        return (grad * (2 * x),)

    @staticmethod
    @jit
    def _variance(x: jax.Array) -> jax.Array:
        """Finish the variance derivative separately, as in jnp.var."""
        return LayerNormPattern._mean(
            DeferredSquare._square(x - LayerNormPattern._mean(x))
        )


DeferredSquare._square.defvjp(
    DeferredSquare._square_forward, DeferredSquare._square_backward
)


class RecenteredLayerNorm(LayerNormPattern):
    r"""Reconstruct the centered features from the input during backward.

    The backward pass needs the centered row $c$. If the input $x$ is
    already in memory, the rule can recover $c$ from $x$ and its mean
    $m$ with one subtraction per feature. A bar denotes a row mean.

    $$
    m=\bar x,\qquad c=x-m,\qquad
    r=\operatorname{rsqrt}(\overline{c^2}+10^{-5}),\qquad y=c\,r .
    $$

    The rule saves $x$, $m$ and the reciprocal square root $r$. This
    avoids keeping a separate copy of $c$ or computing the variance
    again. Given the gradient $g$ of loss $L$ with respect to the
    output $y$, the backward pass adds the contributions from $c$
    and $r$ to get $t$. The symbol $\odot$ multiplies matching features.

    $$
    t=g\,r-c\,\overline{g\odot c}\,r^3,\qquad \nabla_x L=t-\bar t .
    $$

    Subtracting the mean of $t$ accounts for the original subtraction
    of $m$. Cubing $r$ can overflow at low precision, especially when
    the row has little variance.

    References:
        [Triton Layer Normalization](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html)
        derives the input, scale and bias gradients.
    """

    @staticmethod
    @jax.custom_vjp
    def run(x: jax.Array) -> jax.Array:
        """Save the row mean and reciprocal standard deviation.

        Args:
            x: Rows of features.

        Returns:
            Each centered row multiplied by its reciprocal standard deviation.
        """
        return RecenteredLayerNorm._forward(x)[0]

    @staticmethod
    def _forward(x: jax.Array) -> tuple[jax.Array, tuple[jax.Array, ...]]:
        """Use one subtraction to compute the numerator and variance."""
        mean = LayerNormPattern._mean(x)
        c = x - mean
        inverse = jax.lax.rsqrt(LayerNormPattern._mean(c * c) + 1e-5)
        return c * inverse, (x, mean, inverse)

    @staticmethod
    def _backward(saved: tuple[jax.Array, ...], grad: jax.Array) -> tuple[jax.Array]:
        """Combine both contributions before subtracting the gradient's mean."""
        x, mean, r = saved
        c = x - mean
        g = grad * r - c * (LayerNormPattern._mean(grad * c) * (r * r * r))
        return (g - LayerNormPattern._mean(g),)


RecenteredLayerNorm.run.defvjp(
    RecenteredLayerNorm._forward, RecenteredLayerNorm._backward
)
