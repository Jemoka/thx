"""Qwen 3.5 packs each query and its output gate into one projection."""

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from theseus.config import field
from .base import Projections
from .grouped import GroupedProjector


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class GatedProjections(Projections):
    """Add an output gate to the projected heads.

    Attributes:
        gate: One unscaled gate value per query feature.
    """

    gate: jax.Array


class GatedGroupedProjector(GroupedProjector):
    """Split Qwen's packed query heads before normalization and rotation."""

    qk_head_norm: bool = field("architecture/qk_head_norm", default=True)

    @property
    def query_projection_width(self) -> int:
        """Each query head has an equally wide gate in the same weight matrix."""
        return 2 * super().query_projection_width

    def input(
        self, x: jax.Array, positions: jax.Array, **kwargs: Any
    ) -> GatedProjections:
        """Separate the gate before normalizing and rotating the queries.

        Args:
            x: Vectors shaped [batch, tokens, features].
            positions: Rotary positions shaped [tokens] or [batch, tokens].
            **kwargs: Extra inputs supplied by the layer.

        Returns:
            Grouped heads and one unscaled gate per query feature.
        """
        packed, k, v = self._project_qkv(x)
        q, gate = jnp.split(packed, 2, axis=-1)
        q, k = self._normalize_and_rotate(q, k, positions)
        return GatedProjections(q, k, v, gate)
