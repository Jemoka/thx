"""Per-token operations shared by the prompt and supervised-row rules."""

import jax
import jax.numpy as jnp
from jax import Array, lax

from theseus.model.layers.rmsnorm import rms


class TokenLayer:
    r"""Describe the per-token layers used by generation and loss rules.

    A sampler needs the last position of each prompt. A loss may need only the
    positions with labels. Both can skip other positions when the layer processes
    each token independently. Here $X$ has one row per token, $I$ lists the
    positions to keep, and $W$ is a weight matrix.

    $$
    (XW)_{I,:}=X_{I,:}W,\qquad F(X)_{I,:}=F(X_{I,:}).
    $$

    The second identity holds for any function $F$ that acts on one row at a time.
    This class supplies the same projections, activations and normalizations to
    both sets of rules. Each rule decides which rows to keep before calling them.

    References:
        theseus.model.layers.mlp.MLP and theseus.model.layers.mlp.QwenMLP
        define the dense and gated updates.
        theseus.model.layers.layernorm.LayerNorm and
        theseus.model.layers.rmsnorm.RMSNorm define the normalizations.
    """

    @staticmethod
    def project(x: Array, w: Array) -> Array:
        """Apply one dense projection to every row.

        Args:
            x: Token features on the last axis.
            w: Matrix with one row per input feature.

        Returns:
            One output feature per column of w.
        """
        return lax.dot_general(x, w, (((x.ndim - 1,), (0,)), ((), ())))

    @staticmethod
    def norm(x: Array, weight: Array, bias: Array) -> Array:
        """Apply GPT's LayerNorm independently to each token.

        Args:
            x: Token features on the last axis.
            weight: Multiplier for each normalized feature.
            bias: Value to add after scaling each feature.

        Returns:
            Normalized features with the learned scale and offset.
        """
        values = x.astype(jnp.float32)
        variance = jnp.var(values, axis=-1, keepdims=True)
        centered = values - values.mean(axis=-1, keepdims=True)
        scaled = centered / jnp.sqrt(variance + 1e-5)
        return weight * scaled.astype(x.dtype) + bias

    @staticmethod
    def normalize(x: Array, weight: Array) -> Array:
        """Apply weighted RMS normalization independently to each token.

        Args:
            x: Token features on the last axis.
            weight: Multiplier for each normalized feature.

        Returns:
            Scaled features in the original dtype.
        """
        scaled = rms(x.astype(jnp.float32), 1e-6) * weight.astype(jnp.float32)
        return scaled.astype(x.dtype)

    @staticmethod
    def mlp(x: Array, up: Array, a: Array, down: Array, b: Array) -> Array:
        """Apply GPT's two dense projections with GELU in between.

        Args:
            x: Token features.
            up: Matrix for the first projection.
            a: Bias before GELU.
            down: Matrix for the second projection.
            b: Bias after the second projection.

        Returns:
            The update to add to each token.
        """
        axes = (1,) * (x.ndim - 1) + (-1,)
        hidden = jax.nn.gelu(TokenLayer.project(x, up) + a.reshape(axes))
        return TokenLayer.project(hidden, down) + b.reshape(axes)

    @staticmethod
    def gated(x: Array, g: Array, u: Array, d: Array) -> Array:
        """Evaluate one gated layer or a batch of independent experts.

        Args:
            x: Token rows, optionally grouped by expert.
            g: Gate matrix for each expert.
            u: Input matrix for each expert.
            d: Output matrix for each expert.

        Returns:
            Per-token outputs of the gated feed-forward layer.
        """
        if g.ndim == 2:
            active = jax.nn.silu(TokenLayer.project(x, g)) * TokenLayer.project(x, u)
            return TokenLayer.project(active, d)
        dims = (((2,), (1,)), ((0,), (0,)))
        gate = jax.nn.silu(lax.dot_general(x, g, dims))
        return lax.dot_general(gate * lax.dot_general(x, u, dims), d, dims)
