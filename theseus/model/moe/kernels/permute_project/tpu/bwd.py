"""Accumulate the weight gradient in expert order on TPU."""

from dataclasses import dataclass

import jax

from ...ragged_dot.tpu.bwd import WeightGradient as ReduceRows


@dataclass(frozen=True)
class WeightGradient:
    """Use XLA's indexed read and MegaBlox for the weight gradient."""

    interpret: bool = False

    def __call__(
        self, x: jax.Array, grad: jax.Array, counts: jax.Array, *, token_ids: jax.Array
    ) -> jax.Array:
        """Accumulate each expert's outer products from its assigned tokens.

        Args:
            x: Input rows shaped [tokens, inputs].
            grad: Output gradients shaped [assignments, outputs].
            counts: Number of assignments per expert.
            token_ids: One input index per assignment in expert order.

        Returns:
            Weight gradients shaped [experts, inputs, outputs].
        """
        return ReduceRows(self.interpret)(x[token_ids], grad, counts)
