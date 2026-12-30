"""Write each projected row directly to its assignment on Blackwell."""

from dataclasses import dataclass

from ...ragged_dot.sm80.fwd import Forward as TritonForward


@dataclass(frozen=True)
class Forward(TritonForward):
    """Restore assignment order in tiles of 128 output features."""

    columns_per_tile: int = 128
    num_stages: int = 3
