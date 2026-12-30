"""Read output gradients in expert order on Blackwell."""

from dataclasses import dataclass

from ..sm80.bwd import Backward as TritonBackward


@dataclass(frozen=True)
class Backward(TritonBackward):
    """Load the gradients for 128 output features together."""

    columns_per_tile: int = 128
    num_stages: int = 3
