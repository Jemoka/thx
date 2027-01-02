"""Grouped queries with compact key and value heads."""

from typing import Any, Literal

import flax.linen as nn
import jax

from theseus.config import configure, field
from theseus.model.parameterization import ParameterGroup, parameterization
from theseus.model.axes import Axes
from theseus.model.layers.rmsnorm import RMSNorm
from theseus.model.layers.rope import RotaryPosEncoding
from .base import Projector, Projections


class GroupedProjector(Projector):
    """Project Q independently and keep one K and V per query group."""

    n_embd: int = field("architecture/n_embd", default=4096)
    n_head: int = field("architecture/n_head", default=32)
    n_kv_head: int = field("architecture/n_kv_head", default=-1)
    head_dim_override: int = field("architecture/head_dim", default=-1)
    bias: bool = field("architecture/attention_bias", default=True)
    rope_theta: float = field("architecture/pos_embed/rope_theta", default=1e6)
    # A scalar default lets strict OmegaConf merges supply the full HF mapping.
    rope_scaling: dict[str, Any] | Literal[False] = field(
        "architecture/pos_embed/rope_scaling", default=False, hash=False
    )
    partial_rotary_factor: float = field(
        "architecture/pos_embed/partial_rotary_factor", default=1.0
    )

    qk_head_norm: bool = field("architecture/qk_head_norm", default=False)

    @property
    def query_projection_width(self) -> int:
        """Total number of features produced by the query projection."""
        return self.n_head * self.head_dim

    @property
    def head_dim(self) -> int:
        """Grouped heads can have a width independent of the residual stream."""
        return (
            self.head_dim_override if self.head_dim_override > 0 else super().head_dim
        )

    @property
    def kv_heads(self) -> int:
        """Number of distinct key and value heads. A value of -1 uses one per query head."""
        return self.n_head if self.n_kv_head == -1 else self.n_kv_head

    #### setup ####

    @classmethod
    def components(cls) -> list[type[Any]]:
        """List other classes whose settings Theseus should collect.

        Returns:
            RMSNorm supplies settings for query and key normalization.
        """
        return [RMSNorm]

    def setup(self) -> None:
        """Keep separate projection names so existing HF checkpoints load directly."""
        if self.kv_heads < 1 or self.n_head % self.kv_heads:
            raise ValueError("KV heads must divide query heads")
        self.q_proj = self.setup_head_projection(self.query_projection_width)
        self.k_proj = self.setup_head_projection(self.kv_heads * self.head_dim)
        self.v_proj = self.setup_head_projection(self.kv_heads * self.head_dim)
        self.o_proj = self.setup_output()
        if self.qk_head_norm:
            self.q_norm = configure(RMSNorm, ndim=self.head_dim, centered=True)
            self.k_norm = configure(RMSNorm, ndim=self.head_dim, centered=True)
        self.rope = RotaryPosEncoding(
            self.head_dim,
            base=self.rope_theta,
            partial_rotary_factor=self.partial_rotary_factor,
            rope_scaling=self.rope_scaling or None,
        )

    def setup_head_projection(self, width: int) -> nn.Dense:
        """Build one query, key or value projection."""
        return nn.Dense(
            width,
            use_bias=self.bias,
            bias_init=parameterization(
                nn.initializers.zeros, group=ParameterGroup.BIAS
            ),
            kernel_init=parameterization(
                nn.initializers.normal(0.02),
                group=ParameterGroup.ATTN_QKV,
                axes=(Axes.N_EMBD.value, Axes.N_ATTN.value),
            ),
            param_dtype=self._param_dtype,
            dtype=self._activation_dtype,
        )

    #### forward ####

    def input(self, x: jax.Array, positions: jax.Array, **kwargs: Any) -> Projections:
        """Project grouped heads and apply rotary positions.

        Args:
            x: Vectors shaped [batch, tokens, features].
            positions: Rotary positions shaped [tokens] or [batch, tokens].
            **kwargs: Extra inputs supplied by the layer.

        Returns:
            Queries and one key and value per group of query heads.
        """
        q, k, v = self._project_qkv(x)
        q, k = self._normalize_and_rotate(q, k, positions)
        return Projections(q, k, v)

    def output(self, y: jax.Array) -> jax.Array:
        """Merge the attended query heads.

        Args:
            y: Values shaped [batch, tokens, heads, value width].

        Returns:
            Token vectors shaped [batch, tokens, features].
        """
        return self.o_proj(y.reshape(*y.shape[:2], -1))

    def _project_qkv(self, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        q = self.q_proj(x).reshape(*x.shape[:2], self.n_head, -1)
        kv_shape = (*x.shape[:2], self.kv_heads, self.head_dim)
        return q, self.k_proj(x).reshape(kv_shape), self.v_proj(x).reshape(kv_shape)

    def _normalize_and_rotate(
        self, q: jax.Array, k: jax.Array, positions: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        if self.qk_head_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        return self.rope(q, k, t=positions)

    #### instrumentation ####

    def flops(self, seq: int) -> float:
        """Count query, shared key, shared value and output projections.

        Args:
            seq: Tokens per sequence.

        Returns:
            Floating-point operations for a forward and backward pass.
        """
        width = (
            self.query_projection_width
            + (2 * self.kv_heads + self.n_head) * self.head_dim
        )
        return float(6 * seq * self.n_embd * width)
