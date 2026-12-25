"""GPT projections between the residual stream and attention heads."""

import math
from dataclasses import dataclass, field as dataclass_field
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp

from flax.linen.spmd import with_logical_constraint

from theseus.config import field
from theseus.model.axes import Axes
from theseus.model.module import Module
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


class Projector(Module):
    """GPT's packed QKV projection and output projection."""

    n_embd: int = field("architecture/n_embd", default=2048)
    n_head: int = field("architecture/n_head", default=16)
    n_layers: int = field("architecture/n_layers", default=32)
    bias: bool = field("architecture/bias", default=True)

    @classmethod
    def components(cls) -> list[type[Any]]:
        """Collect the projector's dependencies.

        Returns:
            An empty list. GPT uses built-in dense layers.
        """
        return []

    @property
    def head_dim(self) -> int:
        """Number of features in each head."""
        if self.n_embd % self.n_head:
            raise ValueError("n_head must divide n_embd")
        return self.n_embd // self.n_head

    def _project_packed_heads(
        self, x: jax.Array, kernel: jax.Array, dimensions: Any, *, precision: Any
    ) -> jax.Array:
        """Partition the weight by head before computing all three projections.

        A flat contiguous split can give a device only queries and part
        of the keys. Expose the head axis before the dot so each device
        computes its own Q, K and V. Dense still owns the flat checkpoint.
        """
        kernel = kernel.reshape(self.n_embd, 3, self.n_head, self.head_dim)
        kernel = with_logical_constraint(
            kernel, (Axes.N_EMBD.value, None, Axes.N_ATTN.value, None)
        )
        packed = jax.lax.dot_general(x, kernel, dimensions, precision=precision)
        return packed.reshape(*x.shape[:-1], 3 * self.n_embd)

    def _make_projection(
        self, width: int, *, output: bool = False, axis: Axes = Axes.N_ATTN
    ) -> nn.Dense:
        axes = (
            (axis.value, Axes.N_EMBD.value)
            if output
            else (Axes.N_EMBD.value, axis.value)
        )
        std = 0.02 / math.sqrt(2 * self.n_layers) if output else 0.02
        return nn.Dense(
            width,
            use_bias=self.bias,
            kernel_init=nn.with_logical_partitioning(
                jax.nn.initializers.normal(stddev=std), axes
            ),
            param_dtype=self._param_dtype,
            dtype=self._activation_dtype,
        )

    def flops(self, seq: int) -> float:
        """Count packed input and output projections.

        Args:
            seq: Tokens per sequence.

        Returns:
            Floating-point operations for a forward and backward pass.
        """
        return float(24 * seq * self.n_embd**2)

    def setup(self) -> None:
        """Keep the GPT checkpoint names and logical axes."""
        projection = self._make_projection(3 * self.n_embd)
        self.c_attn = projection.clone(dot_general=self._project_packed_heads)
        self.c_proj = self._make_projection(
            self.n_embd, output=True, axis=Axes.N_EMBD_OUT
        )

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
