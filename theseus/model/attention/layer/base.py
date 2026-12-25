"""GPT and BERT self-attention with packed QKV weights."""

from ..base import Attention
from ..core import Core
from ..mask import Causal
from ..projector import Projector, RotaryProjector


class SelfAttention(Attention):
    """GPT self-attention, or unrestricted attention for bidirectional models."""

    PROJECTOR = Projector
    MASK = Causal
    CORE = Core


class RopeAttention(SelfAttention):
    """GPT self-attention with rotary position encoding."""

    PROJECTOR = RotaryProjector
