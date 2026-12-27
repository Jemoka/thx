"""Share the centered features used twice in LayerNorm."""

from collections.abc import Iterable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax.extend import core

from theseus.model.flextape import FlexTape
from theseus.registry import flextape


class LayerNormPattern(FlexTape):
    r"""Recognize the normalization before the learned scale and bias.

    LayerNorm treats the last axis of the input as a row of $D$ features.
    For each row $x$, it subtracts the mean $\mu$ and divides by the square
    root of the variance $v$ plus a small constant. That constant keeps
    the divisor nonzero even when every feature has the same value.

    $$
    \mu=\frac{1}{D}\sum_i x_i,\qquad
    v=\frac{1}{D}\sum_i(x_i-\mu)^2,\qquad
    y=\frac{x-\mu}{\sqrt{v+10^{-5}}}.
    $$

    The pattern ends at the normalized row $y$. A rule can replace this
    calculation without changing how the model rounds, scales or shifts
    the result.

    References:
        [Layer Normalization](https://arxiv.org/abs/1607.06450) defines the
        per-example normalization and the learned gain and bias.
    """

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Find rows whose variance uses the input precision.

        JAX promotes low-precision inputs before squaring deviations.
        For example, float16 can store the variance of [550, 0, 0, 0]
        but cannot store the first squared deviation, 412.5². This
        pattern therefore skips float16 inputs. It still recognizes the
        normalization if the caller converts those inputs to float32.

        Args:
            producers: Maps JAX results to the operations that produced them.

        Yields:
            One array description per candidate. Complex variance uses a
            conjugate and needs a different derivative.
        """
        for (x,) in super().match_inputs(producers):
            if (
                isinstance(x, jax.core.ShapedArray)
                and x.ndim
                and x.shape[-1]
                and jnp.issubdtype(x.dtype, jnp.floating)
                and x.dtype.itemsize >= jnp.dtype(jnp.float32).itemsize
            ):
                yield (x,)

    @staticmethod
    def match(x: jax.Array) -> jax.Array:
        """Find LayerNorm with epsilon 1e-5 on the last axis.

        Args:
            x: Features to normalize. Each row ends in the feature axis.

        Returns:
            Each row minus its mean, divided by sqrt(variance + 1e-5).
        """
        return LayerNormPattern._normalize(x)[0]

    @staticmethod
    def _mean(x: jax.Array) -> jax.Array:
        """Keep a length-one feature axis so each mean broadcasts over its row."""
        return x.mean(axis=-1, keepdims=True)

    @staticmethod
    def _normalize(x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Compute the original normalization and retain both row statistics."""
        mean = LayerNormPattern._mean(x)
        scale = jnp.sqrt(jnp.var(x, axis=-1, keepdims=True) + 1e-5)
        return (x - mean) / scale, mean, scale

    @staticmethod
    def _pullback(
        centered: jax.Array,
        scale: jax.Array,
        slope: jax.Array,
        inverse_square: jax.Array,
        grad: jax.Array,
    ) -> jax.Array:
        """Add the two mean derivatives in the order used by the original LayerNorm."""
        ds = -jnp.sum((grad * inverse_square) * centered, axis=-1, keepdims=True)
        dv = ds * slope
        dt = (dv / centered.shape[-1]) * (2 * centered)
        variance_grad = dt + LayerNormPattern._mean(-dt)
        numerator = grad / scale
        return (numerator + variance_grad) + LayerNormPattern._mean(-numerator)


@flextape("shared_center")
class SharedCenter(LayerNormPattern):
    r"""Save one centered row for both paths through LayerNorm.

    LayerNorm centers a row of features $x$ by subtracting the row mean.
    It uses the centered values $c$ twice, first to calculate the divisor
    $s$ and then to produce the normalized output $y$. A bar denotes
    the mean over the row.

    $$
    c=x-\bar x,\qquad s=\sqrt{\overline{c^2}+10^{-5}},\qquad y=c/s.
    $$

    JAX can keep both the centered values $c$ and the derivative $2c$
    of their squares until the backward pass. This FlexTape keeps
    just the centered values. When the backward pass needs the derivative,
    it doubles $c$ instead of reading a second array from memory.

    The loss $L$ depends on $c$ through both parts of the division.
    Given the gradient $g$ of $L$ with respect to $y$, the numerator
    contributes $u$ and the divisor contributes $t$ to the gradient
    of $c$. The symbol $\odot$ multiplies corresponding features.

    $$
    u=g/s,\qquad t=-\frac{\overline{g\odot c}}{s^3}c,\qquad
    \nabla_x L=\bigl(u+(t-\bar t)\bigr)-\bar u .
    $$

    The rule also saves three numbers per row derived from $s$.
    It uses them to compute $u$ and $t$ without repeating the variance
    calculation. Subtracting each contribution's mean separately keeps
    the additions in the same order as JAX's original derivative.

    Warning:
        This rule uses a custom reverse pass. It does not support ``jax.jvp``.
        XLA can still change reduction order and rounding.

    References:
        [Yu and He on fusion-aware checkpointing](https://proceedings.mlsys.org/paper_files/paper/2023/file/8a27bb69950c0b46cdb36d10e5514cc8-Paper-mlsys2023.pdf)
        explain when recomputing a pointwise operation can avoid storing its result.
    """

    @staticmethod
    @jax.custom_vjp
    def run(x: jax.Array) -> jax.Array:
        """Normalize each row using one subtraction of its mean.

        Args:
            x: Input with features on the last axis.

        Returns:
            Normalized features with the same shape as x.
        """
        return SharedCenter._forward(x)[0]

    @staticmethod
    def _forward(x: jax.Array) -> tuple[jax.Array, tuple[jax.Array, ...]]:
        """Keep the centered features and three scalars per row for backward."""
        centered = x - LayerNormPattern._mean(x)
        scale = jnp.sqrt(LayerNormPattern._mean(jnp.square(centered)) + 1e-5)
        return centered / scale, (
            centered,
            scale,
            0.5 / scale,
            jax.lax.integer_pow(scale, -2),
        )

    @staticmethod
    def _backward(saved: tuple[jax.Array, ...], grad: jax.Array) -> tuple[jax.Array]:
        """Use the saved center for both the numerator and variance derivatives."""
        centered, scale, slope, inverse_square = saved
        return (
            LayerNormPattern._pullback(centered, scale, slope, inverse_square, grad),
        )


SharedCenter.run.defvjp(SharedCenter._forward, SharedCenter._backward)
