from typing import List, Type, Any

import jax
import flax.linen as nn

from theseus.base.axis import ShardingPlan
from theseus.config import field, configure
from theseus.model.parameterization import ActivationGroup, scale_activation
from theseus.model.module import Module
from theseus.model.layers import LayerNorm, NeoXMLP
from theseus.model.attention import GroupedSelfAttention


class GPTNeoXDecoderBlock(Module):
    dropout: float = field("architecture/dropout", default=0.0)
    use_parallel_residual: bool = field(
        "architecture/use_parallel_residual", default=True
    )

    @classmethod
    def components(cls) -> List[Type[Any]]:
        return [LayerNorm, GroupedSelfAttention, NeoXMLP]

    @property
    def sharding(self) -> ShardingPlan:
        return ShardingPlan(tp=[])

    def flops(self, seq: int) -> float:
        return float(self.attn.flops(seq) + self.mlp.flops(seq))

    def setup(self) -> None:
        self.ln_1 = configure(LayerNorm)
        self.attn = configure(GroupedSelfAttention, use_sliding_window=False)
        self.ln_2 = configure(LayerNorm)
        self.mlp = configure(NeoXMLP)
        self.dropout_layer = nn.Dropout(rate=self.dropout)

    def __call__(self, x: jax.Array, **kwargs: Any) -> jax.Array:
        deterministic = kwargs.get("deterministic", False)
        attn_out = self.attn(self.ln_1(x), **kwargs)
        residual = x + scale_activation(
            self.dropout_layer(attn_out, deterministic=deterministic),
            ActivationGroup.RESIDUAL,
        )
        mlp_input = x if self.use_parallel_residual else residual
        mlp_out = self.mlp(self.ln_2(mlp_input), **kwargs)
        x = residual + scale_activation(
            self.dropout_layer(mlp_out, deterministic=deterministic),
            ActivationGroup.RESIDUAL,
        )
        return x
