"""Accumulate gradients from the original token rows on Ampere and Ada."""

from dataclasses import dataclass

from ...ragged_dot.sm80.bwd import WeightGradient as TritonWeightGradient


@dataclass(frozen=True)
class WeightGradient(TritonWeightGradient):
    """Reuse each token load across a tile of output columns on Ampere and Ada."""

    columns_per_tile: int = 64
    num_stages: int = 3
