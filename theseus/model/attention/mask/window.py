"""Causal attention over a sliding window."""

from theseus.config import field
from .causal import Causal


class CausalWindow(Causal):
    """Limit each query to the last window keys, including its own key.

    With window=3, query 5 can read keys 3, 4 and 5.
    """

    window: int = field("architecture/sliding_window", default=128)

    def __post_init__(self) -> None:
        if self.window < 1:
            raise ValueError("A causal window must contain at least one key")
        super().__post_init__()

    @property
    def key_offsets(self) -> tuple[int | None, int | None]:
        """Count the current key as one of the window's keys."""
        return 1 - self.window, 0
