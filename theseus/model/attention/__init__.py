"""Composable attention with hardware-aware dispatch."""

from .dwim import dwim
from .base import Attention
from .layer import (
    ForkingAttention,
    GatedDeltaNet,
    RotaryForkingAttention,
    SelfAttention,
    RopeAttention,
    GroupedSelfAttention,
    Qwen35Attention,
)

__all__ = [
    "dwim",
    "Attention",
    "GatedDeltaNet",
    "SelfAttention",
    "RopeAttention",
    "GroupedSelfAttention",
    "Qwen35Attention",
    "ForkingAttention",
    "RotaryForkingAttention",
]
