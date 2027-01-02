from typing import List, Type, Any

import jax

from theseus.base.axis import ShardingPlan
from theseus.config import configure
from theseus.model.parameterization import ActivationGroup, scale_activation
from theseus.model.module import Module
from theseus.model.layers import RMSNorm, LlamaMLP
from theseus.model.attention import GroupedSelfAttention


class LlamaDecoderBlock(Module):
    @classmethod
    def components(cls) -> List[Type[Any]]:
        return [RMSNorm, GroupedSelfAttention, LlamaMLP]

    @property
    def sharding(self) -> ShardingPlan:
        return ShardingPlan(tp=[])

    def flops(self, seq: int) -> float:
        return float(self.attn.flops(seq) + self.mlp.flops(seq))

    def setup(self) -> None:
        self.rms_1 = configure(RMSNorm)
        self.attn = configure(GroupedSelfAttention, use_sliding_window=False)
        self.rms_2 = configure(RMSNorm)
        self.mlp = configure(LlamaMLP)

    def __call__(self, x: jax.Array, **kwargs: Any) -> jax.Array:
        x = x + scale_activation(
            self.attn(self.rms_1(x), **kwargs), ActivationGroup.RESIDUAL
        )
        x = x + scale_activation(
            self.mlp(self.rms_2(x), **kwargs), ActivationGroup.RESIDUAL
        )
        return x
