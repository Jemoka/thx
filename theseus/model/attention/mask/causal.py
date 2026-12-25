"""Causal attention over the full history."""

from .base import Mask


class Causal(Mask):
    """Allow each query to read its own key and all earlier keys."""

    @property
    def key_offsets(self) -> tuple[int | None, int | None]:
        """Stop at the query's own key."""
        return None, 0
