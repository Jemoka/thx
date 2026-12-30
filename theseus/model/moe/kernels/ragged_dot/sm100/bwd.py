"""Use wider output tiles for Blackwell's Triton weight gradient."""

from dataclasses import dataclass

from ..sm80.bwd import WeightGradient as TritonWeightGradient


@dataclass(frozen=True)
class WeightGradient(TritonWeightGradient):
    """Compute 128 columns of each group's weight gradient together."""

    columns_per_tile: int = 128
