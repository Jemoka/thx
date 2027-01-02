"""GPT projections between the residual stream and attention heads."""

import math
from dataclasses import dataclass, field as dataclass_field
from typing import Any, cast

import flax.linen as nn
import jax
import jax.numpy as jnp

from flax.linen.spmd import with_logical_constraint

from theseus.config import configure, field
from theseus.model.axes import Axes
from theseus.model.module import Module
from theseus.model.parameterization import ParameterGroup, parameterization
from theseus.model.utils import using_chip


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Projections:
    """Hold the heads produced for one call.

    Attributes:
        q: Queries shaped [batch, tokens, query heads, key width].
        k: Keys shaped [batch, tokens, key heads, key width].
        v: Values shaped [batch, tokens, key heads, value width].
        payload: Optional projector state for the next call. The layer
            saves it alongside the core's state.
    """

    q: jax.Array
    k: jax.Array
    v: jax.Array
    payload: dict[str, Any] | None = dataclass_field(default=None, kw_only=True)


class QKVProjectorDense(Module):
    """Project queries, keys and values together, splitting work by head.

    Apologies. Why are we reimplementing Dense in a projector?

    GPT checkpoints group columns by query, key and value.
    Here is the column order for four heads.

        Q1 Q2 Q3 Q4 | K1 K2 K3 K4 | V1 V2 V3 V4

    What happens if two devices split those columns in half?
    The first device has no values. The second has no queries.

    We split each group by head before multiplying.

        Device 1: Q1 Q2 | K1 K2 | V1 V2
        Device 2: Q3 Q4 | K3 K4 | V3 V4

    Each device can now compute attention for its own heads.
    We keep the weights flat for checkpoints and optimizers.
    The compiler may still need to redistribute the weights.
    """

    n_embd: int = field("architecture/n_embd", default=2048)
    n_head: int = field("architecture/n_head", default=16)
    use_bias: bool = field("architecture/bias", default=True)

    #### setup ####

    @classmethod
    def components(cls) -> list[type[Any]]:
        return []

    def setup(self) -> None:
        if self.n_embd % self.n_head:
            raise ValueError("n_head must divide n_embd")
        self.kernel = self.param(
            "kernel",
            parameterization(
                nn.initializers.normal(0.02),
                axes=(Axes.N_EMBD.value, Axes.N_ATTN.value),
                group=ParameterGroup.ATTN_QKV,
            ),
            (self.n_embd, 3 * self.n_embd),
            self._param_dtype,
        )
        self.bias = (
            self.param(
                "bias",
                parameterization(nn.initializers.zeros, group=ParameterGroup.BIAS),
                (3 * self.n_embd,),
                self._param_dtype,
            )
            if self.use_bias
            else None
        )

    #### forward ####

    def __call__(self, x: jax.Array) -> jax.Array:
        x, kernel, bias = nn.dtypes.promote_dtype(
            x, self.kernel, self.bias, dtype=self._activation_dtype
        )
        kernel = kernel.reshape(self.n_embd, 3, self.n_head, -1)
        kernel = with_logical_constraint(
            kernel, (Axes.N_EMBD.value, None, Axes.N_ATTN.value, None)
        )
        packed = jnp.tensordot(x, kernel, axes=1)
        packed = packed.reshape(*x.shape[:-1], 3 * self.n_embd)
        if bias is not None:
            packed += bias.reshape((1,) * (packed.ndim - 1) + (-1,))
        return packed


class Projector(Module):
    """GPT's packed QKV projection and output projection."""

    n_embd: int = field("architecture/n_embd", default=2048)
    n_head: int = field("architecture/n_head", default=16)
    n_layers: int = field("architecture/n_layers", default=32)
    bias: bool = field("architecture/bias", default=True)

    @property
    def head_dim(self) -> int:
        """Number of features in each head."""
        if self.n_embd % self.n_head:
            raise ValueError("n_head must divide n_embd")
        return self.n_embd // self.n_head

    #### setup ####

    @classmethod
    def components(cls) -> list[type[Any]]:
        return [QKVProjectorDense]

    def setup(self) -> None:
        """Keep the GPT checkpoint names and logical axes."""
        self.c_attn = self.setup_projection()
        self.c_proj = self.setup_output()

    def setup_projection(self) -> Module:
        """Build the packed query, key and value projection."""
        return cast(Module, configure(QKVProjectorDense))

    def setup_output(self) -> nn.Dense:
        """Project the attended heads back to the embedding width."""
        return nn.Dense(
            self.n_embd,
            use_bias=self.bias,
            bias_init=parameterization(
                nn.initializers.zeros, group=ParameterGroup.BIAS
            ),
            kernel_init=parameterization(
                nn.initializers.normal(0.02 / math.sqrt(2 * self.n_layers)),
                axes=(Axes.N_ATTN.value, Axes.N_EMBD.value),
                group=ParameterGroup.ATTN_OUT,
            ),
            param_dtype=self._param_dtype,
            dtype=self._activation_dtype,
        )

    #### forward ####

    def __call__(self, *args: Any, **kwargs: Any) -> Projections:
        """Use input() or output() to choose a projection.

        Args:
            *args: Unused positional arguments.
            **kwargs: Unused keyword arguments.

        Raises:
            NotImplementedError: Calling the projector directly has no direction.
        """
        raise NotImplementedError("Use projector.input() or projector.output()")

    def input(self, x: jax.Array, positions: jax.Array, **kwargs: Any) -> Projections:
        """Split GPT's packed projection into query, key and value heads.

        Args:
            x: Vectors shaped [batch, tokens, features].
            positions: Unused here. Rotary projectors use these positions.
            **kwargs: Extra inputs supplied by the layer.

        Returns:
            Three arrays shaped [batch, tokens, heads, features per head].
        """
        packed = self.c_attn(x)
        # A flat split avoids three padded gradients on CPU. On a mesh it
        # can redistribute heads across devices, so keep the QKV axis explicit.
        if using_chip("cpu") and jax.sharding.get_abstract_mesh().size <= 1:
            q, k, v = jnp.split(packed, 3, axis=-1)
            shape = (*x.shape[:2], self.n_head, self.head_dim)
            return Projections(q.reshape(shape), k.reshape(shape), v.reshape(shape))
        packed = packed.reshape(*x.shape[:2], 3, self.n_head, self.head_dim)
        return Projections(packed[:, :, 0], packed[:, :, 1], packed[:, :, 2])

    def output(self, y: jax.Array) -> jax.Array:
        """Merge the heads and apply GPT's output projection.

        Args:
            y: Values shaped [batch, tokens, heads, value width].

        Returns:
            Token vectors shaped [batch, tokens, features].
        """
        return self.c_proj(y.reshape(*y.shape[:2], -1))

    #### instrumentation ####

    def flops(self, seq: int) -> float:
        """Count packed input and output projections.

        Args:
            seq: Tokens per sequence.

        Returns:
            Floating-point operations for a forward and backward pass.
        """
        return float(24 * seq * self.n_embd**2)
