"""Accumulate gradients from the original token rows on Blackwell."""

from dataclasses import dataclass

from ...ragged_dot.sm80.bwd import WeightGradient as TritonWeightGradient


@dataclass(frozen=True)
class WeightGradient(TritonWeightGradient):
    """Reuse each token load across 128 output columns on Blackwell."""

    columns_per_tile: int = 128
    num_stages: int = 3
