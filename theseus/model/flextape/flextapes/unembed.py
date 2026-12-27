"""Compute the vocabulary projection and its loss in chunks."""

from collections.abc import Iterable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax.extend import core

from theseus.model.loss import cross_entropy
from theseus.model.unembed import unembed
from theseus.model.flextape import FlexTape, slot, slots
from theseus.registry import flextape


@flextape("chunked_unembed")
class ChunkedUnembed(FlexTape):
    r"""Replace a vocabulary projection and its cross-entropy loss together.

    Each token has a feature vector $x$. Its dot product with row $w_i$ of the
    weight matrix scores vocabulary entry $i$. Slot 0 captures any function
    $f$ the model applies to each score before softmax. Without a transform,
    $f$ leaves each score unchanged. The loss compares the score of the target
    $t$ with all the scores for that token.

    $$
    z_i = f(x^\top w_i), \qquad
    \ell = \log\!\left(\sum_i e^{z_i}\right) - z_t .
    $$

    A full table of scores has one entry per token and vocabulary item. When
    only the loss is needed, this FlexTape works on a few tokens at a time.
    During training it computes their gradients before discarding their
    scores. The mean excludes targets marked -1 and is zero if every target is
    ignored.

    References:
        theseus.model.unembed.unembed implements both levels of chunking.
        [PyTorch's Liger integration](https://pytorch.org/blog/peak-performance-minimized-memory/)
        also combines the projection and loss to reduce peak memory.
    """

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Given the model's operations, find inputs to try with ``match(x, w, targets)``.

        Look for ``x @ w.T``. Then try each integer array that has
        one entry per token in ``x``. FlexTape checks whether the loss
        actually uses that array as its targets.

        Args:
            producers: Maps each result to the JAX operation that produced it.

        Yields:
            The shapes and dtypes of the token features, vocabulary weights
            and target indices, in that order.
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
        logits = slot[0](x @ w.T)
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
        logits, loss = unembed(x, w, targets, score_transform=slots[0] or None)
        assert loss is not None
        return logits, loss
