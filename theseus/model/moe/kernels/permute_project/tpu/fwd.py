"""Gather tokens in group order before the TPU matrix multiply."""

from dataclasses import dataclass

import jax

from ...ragged_dot.tpu.fwd import Forward as Project


@dataclass(frozen=True)
class Forward:
    """Use XLA's indexed read and the TPU ragged dot."""

    interpret: bool = False

    def __call__(
        self,
        x: jax.Array,
        weights: jax.Array,
        counts: jax.Array,
        *,
        token_ids: jax.Array,
    ) -> jax.Array:
        """Gather each assignment's token and project it with its expert.

        Args:
            x: Input rows shaped [tokens, inputs].
            weights: Expert matrices shaped [experts, inputs, outputs].
            counts: Number of assignments per expert.
            token_ids: One input index per assignment in expert order.

        Returns:
            Rows shaped [assignments, outputs] with zero padding.
        """
        return Project(self.interpret)(x[token_ids], weights, counts)
