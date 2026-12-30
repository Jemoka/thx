"""Import the built-in rules that FlexTape applies by default."""

from .fusion_gather import MaskedGather
from .gated_swiglu import ReplaySwiGLU
from .gelu import ReplayGELU
from .layernorm_shared import SharedCenter
from .local_experts import LocalExperts
from .permute_project import PermutedMatmul
from .project_combine import RestoredMatmul
from .qwen_adjoint import UnrolledReadoutBackward
from .qwen_projection import ProjectionSlices
from .qwen_scan import Unroll, UnrolledReadout
from .ragged_dot import GroupedMatmul
from .routemoe_combine import GatherExpertGradients
from .squared_relu import SquaredReLU
from .unembed import ChunkedUnembed
from .generation import SplitProjection

__all__ = [
    "ChunkedUnembed",
    "GatherExpertGradients",
    "GroupedMatmul",
    "LocalExperts",
    "MaskedGather",
    "PermutedMatmul",
    "ProjectionSlices",
    "ReplayGELU",
    "ReplaySwiGLU",
    "SharedCenter",
    "SplitProjection",
    "SquaredReLU",
    "Unroll",
    "UnrolledReadout",
    "UnrolledReadoutBackward",
    "RestoredMatmul",
]
