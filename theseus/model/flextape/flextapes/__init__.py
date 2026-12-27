"""Import the built-in rules that FlexTape applies by default."""

from .fusion_gather import MaskedGather
from .gated_swiglu import ReplaySwiGLU
from .gelu import ReplayGELU
from .layernorm_shared import SharedCenter
from .qwen_adjoint import UnrolledReadoutBackward
from .qwen_projection import ProjectionSlices
from .qwen_scan import Unroll, UnrolledReadout
from .routemoe_combine import GatherExpertGradients
from .squared_relu import SquaredReLU
from .unembed import ChunkedUnembed
from .generation import SplitProjection

__all__ = [
    "ChunkedUnembed",
    "GatherExpertGradients",
    "MaskedGather",
    "ProjectionSlices",
    "ReplayGELU",
    "ReplaySwiGLU",
    "SharedCenter",
    "SplitProjection",
    "SquaredReLU",
    "Unroll",
    "UnrolledReadout",
    "UnrolledReadoutBackward",
]
