"""Project Qwen 3.5 linear attention inputs and convolve each QKV channel."""

from dataclasses import dataclass
from functools import partial
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp

from theseus.config import field
from theseus.model.parameterization import ParameterGroup, parameterization
from theseus.model.axes import Axes
from .base import Projector
from .gated import GatedProjections


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class GatedDeltaProjections(GatedProjections):
    """Supply the extra weights for the delta rule.

    Attributes:
        log_decay: Log fraction of the state retained per token and head.
        beta: Fraction of each prediction error to write back.
    """

    log_decay: jax.Array
    beta: jax.Array


class GatedDeltaProjector(Projector):
    """Mix the last few QKV projections and compute the three delta-rule gates."""

    n_embd: int = field("architecture/n_embd", default=1024)
    n_head: int = field("architecture/linear_num_value_heads", default=16)
    key_heads: int = field("architecture/linear_num_key_heads", default=16)
    key_dim: int = field("architecture/linear_key_head_dim", default=128)
    value_dim: int = field("architecture/linear_value_head_dim", default=128)
    kernel_size: int = field("architecture/linear_conv_kernel_dim", default=4)

    @classmethod
    def components(cls) -> list[type[Any]]:
        return []

    @property
    def _packed_width(self) -> int:
        return 2 * self.key_heads * self.key_dim + self.n_head * self.value_dim

    def flops(self, seq: int) -> float:
        """Count the head projections and all three gates.

        Args:
            seq: Tokens per sequence.

        Returns:
            Floating-point operations for a forward and backward pass.
        """
        width = self._packed_width + 2 * self.n_head * (self.value_dim + 1)
        return float(6 * seq * self.n_embd * width)

    def setup(self) -> None:
        """Keep Qwen's weight names, initializers and tensor-parallel axes."""
        if self.key_heads < 1 or self.n_head < 1 or self.n_head % self.key_heads:
            raise ValueError("Linear key heads must divide linear value heads")
        if self.kernel_size < 1:
            raise ValueError("The convolution needs at least one input token")
        dense = partial(
            nn.Dense,
            use_bias=False,
            param_dtype=self._param_dtype,
            dtype=self._activation_dtype,
        )
        gate_init = parameterization(
            nn.initializers.normal(0.02), group=ParameterGroup.LINEAR_ATTN_IN
        )
        axes = (Axes.N_EMBD.value, Axes.N_ATTN.value)
        inputs = parameterization(
            nn.initializers.normal(0.02), group=ParameterGroup.LINEAR_ATTN_IN, axes=axes
        )
        self.in_proj_qkv = dense(self._packed_width, kernel_init=inputs)
        self.in_proj_z = dense(self.n_head * self.value_dim, kernel_init=inputs)
        self.in_proj_b = dense(self.n_head, kernel_init=gate_init)
        self.in_proj_a = dense(self.n_head, kernel_init=gate_init)
        self.out_proj = dense(
            self.n_embd,
            kernel_init=parameterization(
                nn.initializers.normal(0.02),
                group=ParameterGroup.LINEAR_ATTN_OUT,
                axes=axes[::-1],
            ),
        )
        self.conv_weight = self.param(
            "conv_weight",
            parameterization(
                nn.initializers.normal(0.02),
                group=ParameterGroup.CONV,
                axes=(Axes.N_ATTN.value, None),
            ),
            (self._packed_width, self.kernel_size),
            self._param_dtype,
        )
        self.dt_bias = self.param(
            "dt_bias",
            parameterization(nn.initializers.ones, group=ParameterGroup.DELTA_DT_BIAS),
            (self.n_head,),
            self._param_dtype,
        )
        self.A_log = self.param(
            "A_log",
            parameterization(nn.initializers.zeros, group=ParameterGroup.DELTA_A_LOG),
            (self.n_head,),
            self._param_dtype,
        )

    def input(
        self,
        x: jax.Array,
        positions: jax.Array | None = None,
        *,
        conv_state: jax.Array | None = None,
        **kwargs: Any,
    ) -> GatedDeltaProjections:
        """Convolve each projected channel with its own preceding inputs.

        A width-four convolution reads A B C D, then B C D E.
        Save C D E for the next call.

        Args:
            x: Vectors shaped [batch, tokens, features].
            positions: Unused. Delta attention has no rotary positions.
            conv_state: Previous raw projections, oldest first.
                Omit to start with zero history.
            **kwargs: Unused layer options.

        Returns:
            Convolved heads, gates, update weights and log decays.
            The payload contains the next convolution history under "conv_state".
        """
        batch, length = x.shape[:2]
        packed = self.in_proj_qkv(x)
        gate = self.in_proj_z(x).reshape(batch, length, self.n_head, self.value_dim)
        beta = jax.nn.sigmoid(self.in_proj_b(x).astype(jnp.float32))
        log_decay = -jnp.exp(self.A_log.astype(jnp.float32)) * jax.nn.softplus(
            self.in_proj_a(x).astype(jnp.float32) + self.dt_bias.astype(jnp.float32)
        )

        weight = jnp.asarray(self.conv_weight, dtype=self._activation_dtype)
        if conv_state is None:
            history = jnp.pad(packed, ((0, 0), (self.kernel_size - 1, 0), (0, 0)))
        else:
            history = jnp.concatenate((conv_state, packed), axis=1)
        if length == 1:
            mixed = jnp.einsum("bkc,ck->bc", history, weight)[:, None, :]
        else:
            windows = jnp.stack(
                [history[:, i : i + length] for i in range(self.kernel_size)], axis=-1
            )
            mixed = jnp.einsum("btck,ck->btc", windows, weight)

        width = self.key_heads * self.key_dim
        # Slices avoid redistributing heads in the backward pass of jnp.split.
        qkv = jax.nn.silu(mixed)
        q = qkv[..., :width].reshape(batch, length, self.key_heads, self.key_dim)
        k = qkv[..., width : 2 * width].reshape(q.shape)
        v = qkv[..., 2 * width :].reshape(gate.shape)
        # Each group of value heads uses the same query and key.
        if self.key_heads != self.n_head:
            q = jnp.repeat(q, self.n_head // self.key_heads, axis=2)
            k = jnp.repeat(k, self.n_head // self.key_heads, axis=2)
        return GatedDeltaProjections(
            q, k, v, gate, log_decay, beta, payload={"conv_state": history[:, length:]}
        )

    def output(self, y: jax.Array) -> jax.Array:
        """Merge the normalized value heads.

        Args:
            y: Values shaped [batch, tokens, heads, value width].

        Returns:
            Token vectors shaped [batch, tokens, features].
        """
        return self.out_proj(y.reshape(*y.shape[:2], self.n_head * self.value_dim))
