"""Compute the vocabulary projection and its loss in chunks."""

from collections.abc import Iterable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax.extend import core

from theseus.model.loss import cross_entropy
from theseus.model.unembed import unembed
from theseus.model.flextape import FlexTape
from theseus.registry import flextape


@flextape("chunked_unembed")
class ChunkedUnembed(FlexTape):
    """Replace a vocabulary projection and its cross-entropy loss together.

    Each row of x describes one token. Multiplying it by the transpose of
    the weight matrix gives one score per vocabulary entry. For target t,
    the loss is logsumexp(scores) - scores[t]. Ignore targets equal to -1.

    Computing the loss a few rows at a time limits temporary storage.
    Training can discard the scores once their gradients are available.
    """

    @classmethod
    def input_signatures(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Look for a matrix multiplication that uses transposed weights.

        Args:
            producers: Maps each visible result to the operation that made it.

        Yields:
            Types for the features, weights and one integer target per token.
        """
        targets = {
            v.aval
            for eq in producers.values()
            for v in eq.invars
            if isinstance(v, core.Var)
            and isinstance(v.aval, jax.core.ShapedArray)
            and jnp.issubdtype(v.aval.dtype, jnp.signedinteger)
        }
        for eq in producers.values():
            if eq.primitive is not jax.lax.dot_general_p:
                continue
            features, rhs = eq.invars[:2]
            if not isinstance(rhs, core.Var):
                continue
            transpose = producers.get(rhs)
            if transpose is None or transpose.primitive is not jax.lax.transpose_p:
                continue
            x, w = features.aval, transpose.invars[0].aval
            if not isinstance(x, jax.core.ShapedArray) or not isinstance(
                w, jax.core.ShapedArray
            ):
                continue
            if w.ndim != 2 or x.ndim < 1 or w.shape[1] != x.shape[-1]:
                continue
            if x.dtype != w.dtype or not jnp.issubdtype(x.dtype, jnp.floating):
                continue
            for t in targets:
                if t.shape == x.shape[:-1]:
                    yield x, w, t

    @staticmethod
    def match(
        x: jax.Array, w: jax.Array, targets: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Project each token onto the vocabulary and average the valid losses.

        Args:
            x: Token features with shape [..., features].
            w: Weights with shape [vocabulary, features].
            targets: One vocabulary index per token, or -1 to ignore it.

        Returns:
            The logits and mean cross-entropy. All ignored targets give zero loss.
        """
        logits = x @ w.T
        return logits, cross_entropy(logits, targets)

    @staticmethod
    def run(
        x: jax.Array, w: jax.Array, targets: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Compute the same logits and loss in chunks on each device.

        Args:
            x: Token features with shape [..., features].
            w: Weights with shape [vocabulary, features].
            targets: One vocabulary index per token, or -1 to ignore it.

        Returns:
            The logits and mean cross-entropy over valid tokens.
        """
        logits, loss = unembed(x, w, targets)
        assert loss is not None
        return logits, loss
