"""Use a masked Triton reduction for expert weight gradients on Hopper.

A group can have fewer rows than a single tile. The input and output
gradients for adjacent groups can share that tile.
"""

from dataclasses import dataclass

from ..sm80.bwd import WeightGradient as TritonWeightGradient


@dataclass(frozen=True)
class WeightGradient(TritonWeightGradient):
    """Pipeline four input tiles for 128 columns of the weight gradient."""

    columns_per_tile: int = 128
    num_stages: int = 4
