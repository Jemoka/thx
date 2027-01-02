import jax
import jax.numpy as jnp
import flax.linen as nn
from typing import List, Type, Any, Optional

from theseus.base.axis import ShardingPlan
from theseus.config import field
from theseus.model.parameterization import ParameterGroup, parameterization
from theseus.model.module import Module


@jax.custom_jvp
def rms(x: jax.Array, eps: float) -> jax.Array:
    """Normalize each row by its root mean square (RMS).

    Each row contains the features along the last axis.
    For each row, compute the scale ``r`` and output ``y``.

        r = 1 / sqrt(mean(row ** 2) + eps)
        y = row * r

    Args:
        x: Floating-point array shaped [..., features].
        eps: Small positive number that prevents division by zero.

    Returns:
        Normalized values with the shape and dtype of ``x``.

    Notes:
        Differentiating ``r`` directly can produce ``r ** 3``.
        For small inputs, this can overflow float16.
        The custom Jacobian-vector product (JVP) reuses ``y`` to avoid cubing ``r``.

    Example:
        Normalize in float32 and restore the input dtype.

            x = jnp.array([1, 2, 3], dtype=jnp.float16)
            y = rms(x.astype(jnp.float32), eps=1e-6).astype(x.dtype)
    """
    return x * _inverse_rms(x, eps)


def _inverse_rms(x: jax.Array, eps: float) -> jax.Array:
    mean_square = jnp.mean(jnp.square(x), axis=-1, keepdims=True)
    return jax.lax.rsqrt(mean_square + eps)


@rms.defjvp
def _rms_jvp(
    primals: tuple[jax.Array, float], tangents: tuple[jax.Array, jax.Array]
) -> tuple[jax.Array, jax.Array]:
    """Differentiate using normalized values to avoid cubing the inverse RMS."""
    x, eps = primals
    dx, d_eps = tangents
    inv_rms = _inverse_rms(x, eps)
    y = x * inv_rms
    projection = jnp.mean(y * dx, axis=-1, keepdims=True)
    dy = (dx - y * (projection + 0.5 * d_eps * inv_rms)) * inv_rms
    return y, dy


class RMSNorm(Module):
    """Root-mean-square layer norm.

    ``centered=True`` switches to the Qwen 3.5 / OLMo-2 convention:
    multiplier is ``1 + weight`` with weight init at 0 (numerically still
    centered at 1, but lets HF checkpoints round-trip).
    """

    ndim: int = field("architecture/n_embd", default=2048)
    eps: float = field("architecture/rms_norm_eps", default=1e-6)
    centered: bool = False

    @classmethod
    def components(cls) -> List[Type[Any]]:
        return []

    @property
    def sharding(self) -> ShardingPlan:
        return ShardingPlan(tp=[])

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        init = nn.initializers.zeros if self.centered else nn.initializers.ones
        weight: jax.Array = self.param(
            "weight",
            parameterization(init, group=ParameterGroup.NORM),
            (self.ndim,),
            self._param_dtype,
        )
        x_norm = rms(x.astype(jnp.float32), self.eps)
        scale = (
            (1.0 + weight.astype(jnp.float32))
            if self.centered
            else weight.astype(jnp.float32)
        )
        return (x_norm * scale).astype(x.dtype)


class RMSNormGated(Module):
    """RMSNorm with a multiplicative ``silu(gate)`` after the weight.

    Used inside the gated-delta-net token mixer (Qwen 3.5 linear-attention
    layers). Weight is initialized to ones — matches HF ``Qwen3_5RMSNormGated``.
    """

    ndim: int = field("architecture/n_embd", default=2048)
    eps: float = field("architecture/rms_norm_eps", default=1e-6)

    @classmethod
    def components(cls) -> List[Type[Any]]:
        return []

    @property
    def sharding(self) -> ShardingPlan:
        return ShardingPlan(tp=[])

    @nn.compact
    def __call__(self, x: jax.Array, gate: Optional[jax.Array] = None) -> jax.Array:
        weight: jax.Array = self.param(
            "weight",
            parameterization(nn.initializers.ones, group=ParameterGroup.NORM),
            (self.ndim,),
            self._param_dtype,
        )
        out_dtype = x.dtype
        x_norm = rms(x.astype(jnp.float32), self.eps)
        x_norm = weight.astype(jnp.float32) * x_norm
        if gate is not None:
            x_norm = x_norm * jax.nn.silu(gate.astype(jnp.float32))
        return x_norm.astype(out_dtype)
