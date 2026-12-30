"""Gather token rows inside the projection tile on Hopper."""

from dataclasses import dataclass

from ...ragged_dot.sm80.fwd import Forward as TritonForward


@dataclass(frozen=True)
class Forward(TritonForward):
    """Reuse each token load across 128 output columns on Hopper."""

    columns_per_tile: int = 128
    num_stages: int = 4
