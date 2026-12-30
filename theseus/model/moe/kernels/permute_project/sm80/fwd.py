"""Gather token rows inside the projection tile on Ampere and Ada."""

from dataclasses import dataclass

from ...ragged_dot.sm80.fwd import Forward as TritonForward


@dataclass(frozen=True)
class Forward(TritonForward):
    """Reuse each token load across a tile of output columns on Ampere and Ada."""

    columns_per_tile: int = 64
    num_stages: int = 3
