"""Qwen 3.5 full and linear attention decoder blocks."""

from typing import Any, List, Type, cast

import jax

from theseus.base.axis import ShardingPlan
from theseus.config import configure
from theseus.model.parameterization import ActivationGroup, scale_activation
from theseus.model.attention import Attention, GatedDeltaNet, Qwen35Attention
from theseus.model.layers import QwenMLP, RMSNorm
from theseus.model.moe.shared import SharedGatedMoE
from theseus.model.module import Module


class Qwen3_5DecoderBlock(Module):
    """Full attention with a dense feed-forward layer."""

    @classmethod
    def components(cls) -> List[Type[Any]]:
        return [RMSNorm, Qwen35Attention, QwenMLP]

    @property
    def sharding(self) -> ShardingPlan:
        return ShardingPlan(tp=[])

    def flops(self, seq: int) -> float:
        return float(self.attn.flops(seq) + self.mlp.flops(seq))

    def setup(self) -> None:
        self.rms_1 = configure(RMSNorm, centered=True)
        self.attn = self.setup_attention()
        self.rms_2 = configure(RMSNorm, centered=True)
        self.mlp = self.setup_mlp()

    def setup_attention(self) -> Attention:
        return cast(Attention, configure(Qwen35Attention))

    def setup_mlp(self) -> Module:
        return cast(Module, configure(QwenMLP))

    def __call__(self, x: jax.Array, **kwargs: Any) -> jax.Array:
        x = x + scale_activation(
            self.attn(self.rms_1(x), **kwargs), ActivationGroup.RESIDUAL
        )
        x = x + scale_activation(
            self.mlp(self.rms_2(x), **kwargs), ActivationGroup.RESIDUAL
        )
        return x


class Qwen3_5LinearDecoderBlock(Qwen3_5DecoderBlock):
    """Gated DeltaNet with a dense feed-forward layer."""

    @classmethod
    def components(cls) -> List[Type[Any]]:
        return [*super().components(), GatedDeltaNet]

    def setup_attention(self) -> Attention:
        return cast(Attention, configure(GatedDeltaNet))


class Qwen3_5MoEDecoderBlock(Qwen3_5DecoderBlock):
    """Full attention with a shared expert and routed experts."""

    @classmethod
    def components(cls) -> List[Type[Any]]:
        return [RMSNorm, Qwen35Attention, SharedGatedMoE]

    def setup_mlp(self) -> Module:
        return cast(Module, configure(SharedGatedMoE))


class Qwen3_5LinearMoEDecoderBlock(Qwen3_5LinearDecoderBlock, Qwen3_5MoEDecoderBlock):
    """Gated DeltaNet with a shared expert and routed experts."""
