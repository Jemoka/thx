import math
import jax
import flax.linen as nn
import jax.numpy as jnp
from typing import List, Type, Any

from theseus.base.axis import ShardingPlan
from theseus.config import field
from theseus.model.axes import Axes
from theseus.model.module import Module
from theseus.model.parameterization import ParameterGroup, parameterization


class MLP(Module):
    n_embd: int = field("architecture/n_embd", default=2048)
    n_layers: int = field("architecture/n_layers", default=32)
    dropout: float = field("architecture/dropout", default=0.0)
    intermediate_size: int = field("architecture/intermediate_size", default=-1)
    bias: bool = field("architecture/bias", default=True)

    @classmethod
    def components(cls) -> List[Type[Any]]:
        return []

    @property
    def sharding(self) -> ShardingPlan:
        return ShardingPlan(tp=[])

    @property
    def _intermediate_features(self) -> int:
        return self.intermediate_size if self.intermediate_size > 0 else 4 * self.n_embd

    def flops(self, seq: int) -> float:
        return float(12 * seq * self.n_embd * self._intermediate_features)

    def setup(self) -> None:
        bias_init = parameterization(nn.initializers.zeros, group=ParameterGroup.BIAS)
        self.c_fc = nn.Dense(
            self._intermediate_features,
            use_bias=self.bias,
            bias_init=bias_init,
            kernel_init=parameterization(
                nn.initializers.normal(0.02),
                axes=(Axes.N_EMBD.value, Axes.N_EMBD_FF.value),
                group=ParameterGroup.MLP_UP,
            ),
            param_dtype=self._param_dtype,
            dtype=self._activation_dtype,
        )
        self.c_proj = nn.Dense(
            self.n_embd,
            use_bias=self.bias,
            bias_init=bias_init,
            kernel_init=parameterization(
                nn.initializers.normal(0.02 / math.sqrt(2 * self.n_layers)),
                axes=(Axes.N_EMBD_FF.value, Axes.N_EMBD.value),
                group=ParameterGroup.MLP_DOWN,
            ),
            param_dtype=self._param_dtype,
            dtype=self._activation_dtype,
        )

    @nn.compact
    def __call__(
        self, x: jax.Array, deterministic: bool = False, **kwargs: Any
    ) -> jax.Array:
        x = self.c_fc(x)
        x = jax.nn.gelu(x)
        x = self.c_proj(x)

        if not deterministic:
            x = nn.Dropout(rate=self.dropout)(x, deterministic=False)

        return x


class QwenMLP(MLP):
    n_embd: int = field("architecture/n_embd", default=4096)
    n_layers: int = field("architecture/n_layers", default=32)
    intermediate_size: int = field("architecture/intermediate_size", default=22016)
    dropout: float = field("architecture/dropout", default=0.0)
    bias: bool = field("architecture/bias", default=False)

    def flops(self, seq: int) -> float:
        # Gated MLP: gate, up and down projections.
        return float(18 * seq * self.n_embd * self._intermediate_features)

    def setup(self) -> None:
        bias_init = parameterization(nn.initializers.zeros, group=ParameterGroup.BIAS)
        up_init = parameterization(
            nn.initializers.normal(0.02),
            group=ParameterGroup.MLP_UP,
            axes=(Axes.N_EMBD.value, Axes.N_EMBD_FF.value),
        )
        self.gate = nn.Dense(
            self._intermediate_features,
            use_bias=self.bias,
            bias_init=bias_init,
            kernel_init=up_init,
            param_dtype=self._param_dtype,
            dtype=self._activation_dtype,
        )
        self.up = nn.Dense(
            self._intermediate_features,
            use_bias=self.bias,
            bias_init=bias_init,
            kernel_init=up_init,
            param_dtype=self._param_dtype,
            dtype=self._activation_dtype,
        )
        self.down = nn.Dense(
            self.n_embd,
            use_bias=self.bias,
            bias_init=bias_init,
            kernel_init=parameterization(
                nn.initializers.normal(0.02 / math.sqrt(2 * self.n_layers)),
                group=ParameterGroup.MLP_DOWN,
                axes=(Axes.N_EMBD_FF.value, Axes.N_EMBD.value),
            ),
            param_dtype=self._param_dtype,
            dtype=self._activation_dtype,
        )

    @nn.compact
    def __call__(
        self, x: jax.Array, deterministic: bool = False, **kwargs: Any
    ) -> jax.Array:
        g = self.gate(x)
        u = self.up(x)
        h = jax.nn.silu(g) * u
        h = self.down(h)
        if not deterministic and self.dropout > 0:
            h = nn.Dropout(rate=self.dropout)(h, deterministic=False)
        return h


class NeoXMLP(MLP):
    n_embd: int = field("architecture/n_embd", default=2048)
    n_layers: int = field("architecture/n_layers", default=24)
    intermediate_size: int = field("architecture/intermediate_size", default=8192)
    dropout: float = field("architecture/dropout", default=0.0)
    bias: bool = field("architecture/bias", default=True)

    def setup(self) -> None:
        bias_init = parameterization(nn.initializers.zeros, group=ParameterGroup.BIAS)
        self.dense_h_to_4h = nn.Dense(
            self._intermediate_features,
            use_bias=self.bias,
            bias_init=bias_init,
            kernel_init=parameterization(
                nn.initializers.normal(0.02),
                group=ParameterGroup.MLP_UP,
                axes=(Axes.N_EMBD.value, Axes.N_EMBD_FF.value),
            ),
            param_dtype=self._param_dtype,
            dtype=self._activation_dtype,
        )
        self.dense_4h_to_h = nn.Dense(
            self.n_embd,
            use_bias=self.bias,
            bias_init=bias_init,
            kernel_init=parameterization(
                nn.initializers.normal(0.02 / math.sqrt(2 * self.n_layers)),
                group=ParameterGroup.MLP_DOWN,
                axes=(Axes.N_EMBD_FF.value, Axes.N_EMBD.value),
            ),
            param_dtype=self._param_dtype,
            dtype=self._activation_dtype,
        )

    @nn.compact
    def __call__(
        self, x: jax.Array, deterministic: bool = False, **kwargs: Any
    ) -> jax.Array:
        x = self.dense_h_to_4h(x)
        # Manual erf-based GELU: avoids XLA pattern-matching jax.nn.gelu
        # into a less precise fused kernel, giving ~100x better parity with PyTorch
        x = x * (jax.lax.erf(x / jnp.sqrt(2.0)) + 1) / 2
        x = self.dense_4h_to_h(x)
        if not deterministic and self.dropout > 0:
            x = nn.Dropout(rate=self.dropout)(x, deterministic=False)
        return x


class LlamaMLP(QwenMLP):
    n_embd: int = field("architecture/n_embd", default=4096)
    n_layers: int = field("architecture/n_layers", default=32)
    intermediate_size: int = field("architecture/intermediate_size", default=11008)
    dropout: float = field("architecture/dropout", default=0.0)
    bias: bool = field("architecture/bias", default=False)

    # Inherits setup/forward from QwenMLP; shapes and activation (SiLU) match Llama
