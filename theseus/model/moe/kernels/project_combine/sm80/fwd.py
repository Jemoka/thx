"""Write each projected row directly to its assignment on Ampere and Ada."""

from dataclasses import dataclass

from ...ragged_dot.sm80.fwd import Forward as TritonForward


@dataclass(frozen=True)
class Forward(TritonForward):
    """Restore assignment order one tile of output features at a time."""

    columns_per_tile: int = 64
    num_stages: int = 3
