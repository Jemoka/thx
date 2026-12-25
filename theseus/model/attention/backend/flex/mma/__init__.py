"""Tensor-core matrix products for Flex attention."""

from typing import NamedTuple

from . import bwd, fwd
from .fwd import MMA, Blackwell, Hopper

__all__ = ["MMA", "Blackwell", "Hopper", "MatrixProducts", "bwd", "fwd"]


class MatrixProducts(NamedTuple):
    """Group the matrix operations for a single chip.

    Attributes:
        forward: Operations that compute scores and accumulate values.
        backward: Operations that reconstruct scores and accumulate gradients.
    """

    forward: type[fwd.MMA]
    backward: type[bwd.MMA]
