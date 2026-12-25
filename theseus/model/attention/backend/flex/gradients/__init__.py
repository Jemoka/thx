"""Backward passes for Flex attention."""

from .base import tiled_gradients

__all__ = ["tiled_gradients"]
