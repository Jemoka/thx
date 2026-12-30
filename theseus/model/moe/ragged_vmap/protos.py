"""Axis markers for ragged_vmap inputs and outputs."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Split:
    """Take one token along this axis. Group sizes assign tokens to groups."""

    axis: int


@dataclass(frozen=True)
class Group:
    """Take one item along this axis and share it within the group."""

    axis: int
