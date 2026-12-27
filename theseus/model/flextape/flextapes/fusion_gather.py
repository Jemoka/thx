"""Differentiate one selected log probability per token."""

from collections.abc import Iterable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.extend import core

from theseus.model.flextape import FlexTape
from theseus.registry import flextape


@flextape("masked_gather")
class MaskedGather(FlexTape):
    r"""Keep log-softmax unchanged and replace the derivative of its gather.

    A loss often reads just the log probability $\ell_y$ of the correct class
    $y$ for each token. The usual backward pass creates an array of zeros and
    writes the incoming gradient $g$ at index $y$. The other classes receive
    zero because changing their log probabilities does not change the selected
    value. Here $d\ell_i$ denotes a change in a log probability, and
    $\bar{\ell}_i$ is the gradient passed back to log-softmax.

    $$
    d\ell_y = \sum_i \mathbf{1}_{i=y}\,d\ell_i,
    \qquad
    \bar{\ell}_i = g\,\mathbf{1}_{i=y}.
    $$

    This rule compares each class index $i$ with $y$. A match gives one and
    every other comparison gives zero. JAX can combine that comparison with the
    backward pass through log-softmax, avoiding a separate write into the array
    of zeros. The tradeoff is that forward-mode differentiation reads the entire
    row.

    This rule applies when ``cross_entropy(logits, targets)`` receives
    logits computed outside the traced function. If FlexTape sees
    ``cross_entropy(x @ w.T, targets)``, ``ChunkedUnembed`` tries the
    whole expression first. When it matches, each chunk computes its
    own gradient and there is no log-softmax gather left to rewrite.

    References:
        ``theseus.model.loss.cross_entropy`` selects one log probability per token.
        ``theseus.model.unembed.scan_rows`` computes the chunked gradient.
        [TRL](https://github.com/huggingface/trl/blob/main/trl/trainer/utils.py#L498-L525)
        documents the selected log probability. This rule changes only its gather derivative.
    """

    NICE = 1

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Find a single class index for each row of log probabilities.

        Args:
            producers: Operations that computed the values in the function.

        Yields:
            Score and label shapes for the visitor to check against the pattern.
        """
        for eq in producers.values():
            if eq.params.get("name") != "take_along_axis" or len(eq.invars) != 2:
                continue
            values, indices = eq.invars
            if not isinstance(values, core.Var) or not isinstance(indices, core.Var):
                continue
            softmax = producers.get(values)
            expand = producers.get(indices)
            if softmax is None or softmax.params.get("name") != "log_softmax":
                continue
            if expand is None or expand.primitive is not lax.broadcast_in_dim_p:
                continue
            scores = softmax.invars[0].aval
            labels = expand.invars[0].aval
            if (
                isinstance(scores, jax.core.ShapedArray)
                and isinstance(labels, jax.core.ShapedArray)
                and scores.ndim
                and scores.shape[-1]
                and scores.dtype == jnp.float32
                and labels.shape == scores.shape[:-1]
                and jnp.issubdtype(labels.dtype, jnp.integer)
            ):
                source = softmax.invars[0]
                cast = producers.get(source) if isinstance(source, core.Var) else None
                if (
                    cast is not None
                    and cast.primitive is lax.convert_element_type_p
                    and isinstance(cast.invars[0].aval, jax.core.ShapedArray)
                    and jnp.issubdtype(cast.invars[0].aval.dtype, jnp.floating)
                ):
                    yield cast.invars[0].aval, labels
                else:
                    yield scores, labels

    @staticmethod
    def match(scores: Array, labels: Array) -> Array:
        """Find one selected log probability per row.

        Args:
            scores: Scores with classes on the last axis.
            labels: One integer class index per row.

        Returns:
            Selected log probabilities with a final axis of size one.
        """
        logp = jax.nn.log_softmax(scores.astype(jnp.float32))
        return jnp.take_along_axis(logp, labels[..., None], axis=-1)

    @staticmethod
    def _index(labels: Array, size: int) -> Array:
        """Count negative indices from the end of the vocabulary, as JAX does."""
        if labels.dtype.itemsize < 4:
            labels = labels.astype(jnp.int32)
        return jnp.where(labels < 0, labels + size, labels)[..., None]

    @staticmethod
    @jax.custom_jvp
    def _pick(values: Array, labels: Array) -> Array:
        """Keep the ordinary gather in the forward pass."""
        return jnp.take_along_axis(values, labels[..., None], axis=-1)

    @staticmethod
    def _tangent(primals: Any, tangents: Any) -> tuple[Array, Array]:
        """Select the change in the requested class by masking the other classes."""
        values, labels = primals
        change, _ = tangents
        width = values.shape[-1]
        active = jnp.arange(width) == MaskedGather._index(labels, width)
        return MaskedGather._pick(values, labels), jnp.where(active, change, 0).sum(
            -1, keepdims=True
        )

    @staticmethod
    def run(scores: Array, labels: Array) -> Array:
        """Select the same probabilities with a masked derivative.

        Args:
            scores: Scores with classes on the last axis.
            labels: One integer class index per row.

        Returns:
            One log probability per row, retaining the class axis.
        """
        result: Array = MaskedGather._pick(
            jax.nn.log_softmax(scores.astype(jnp.float32)), labels
        )
        return result


MaskedGather._pick.defjvp(MaskedGather._tangent)
