"""Expose the last prompt position to the compiler before sampling."""

from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.extend import core

from theseus.base.axis import Axis
from theseus.model.flextape import FlexTape
from theseus.registry import flextape

Graph = Mapping[Any, Any]
Inputs = Iterable[tuple[Any, ...]]


@flextape("split_projection")
class SplitProjection(FlexTape):
    r"""Separate the final prompt scores from the scores of earlier tokens.

    The model normally produces a full set of vocabulary scores for each token in
    the prompt. To sample the next token, it only needs the last row. In the
    feature matrix $X$, the earlier rows form $P$ and the last row is $x$. Each
    row of $W$ represents one vocabulary entry.

    $$
    X W^\top =
    \begin{bmatrix} P W^\top \\ x W^\top \end{bmatrix},
    \qquad
    \operatorname{last}(X W^\top) = x W^\top.
    $$

    This FlexTape multiplies the two parts separately and joins the scores in
    their original order. When the sampler reads only the last row, XLA can skip
    the entire product for $P$. If a caller reads every row, splitting the product
    can cost more.

    References:
        [Llama](https://huggingface.co/docs/transformers/model_doc/llama)
        documents the final-token use case under logits_to_keep.
        theseus.inference.base.InferenceJob._generate selects the last row.
    """

    NICE = -20

    @staticmethod
    def _projections(producers: Graph) -> Inputs:
        """Read both operands of each matrix product with a transposed table."""
        for eq in producers.values():
            if eq.primitive is not lax.dot_general_p:
                continue
            x, rhs = eq.invars[:2]
            transpose = producers.get(rhs)
            if transpose is not None and transpose.primitive is lax.transpose_p:
                table = transpose.invars[0]
                if table.aval.ndim == 2 and x.aval.ndim >= 2:
                    yield x.aval, table, eq.outvars[0]

    @staticmethod
    def last_row_sources(producers: Graph) -> Iterable[Any]:
        """Find the full sequences from which callers select the last token.

        Args:
            producers: Graph variables mapped to the operations that produced them.

        Yields:
            The input variable of each slice that keeps only the last row
            on the token axis. For ``scores[:, -1:, :]``, this is ``scores``
            with all token positions still present.
        """
        for eq in producers.values():
            if eq.primitive is not lax.slice_p:
                continue
            x = eq.invars[0].aval
            if x.ndim < 2 or x.shape[-2] <= 1:
                continue
            result = eq.outvars[0].aval
            if eq.params["start_indices"][-2] == x.shape[-2] - 1 and result.shape == (
                *x.shape[:-2],
                1,
                x.shape[-1],
            ):
                yield eq.invars[0]

    @staticmethod
    def _prompt_lengths(producers: Graph) -> set[tuple[int, ...]]:
        """Recognize a prompt by matching padding on the cache and its mask."""
        cache, mask = set(), set()
        for eq in producers.values():
            if eq.params.get("name") != "_pad":
                continue
            x, y = eq.invars[0].aval, eq.outvars[0].aval
            if x.ndim < 2 or x.shape[1] >= y.shape[1]:
                continue
            shape = (*x.shape[:2], y.shape[1])
            if x.ndim == 4:
                cache.add(shape)
            elif x.ndim == 2 and x.dtype == jnp.bool_:
                mask.add(shape)
        return {dims[:2] for dims in cache & mask}

    @classmethod
    def match_inputs(cls, producers: Graph) -> Inputs:
        """Look for a transposed table during prefill or before a final slice.

        Args:
            producers: Operations in the forward pass.

        Yields:
            Token features and the matching vocabulary table.
        """
        mesh = jax.sharding.get_abstract_mesh()
        if (
            not mesh.empty
            and mesh.size > 1
            and (mesh.manual_axes or mesh.shape.get(Axis.DATA) != mesh.size)
        ):
            return
        prompts = cls._prompt_lengths(producers)
        # A final-token metric can share scores with a full training loss.
        # Only follow a slice through pointwise operations with a single use.
        uses = Counter(
            v for eq in producers.values() for v in eq.invars if isinstance(v, core.Var)
        )
        selected = set()
        for value in cls.last_row_sources(producers):
            while uses[value] == 1 and value in producers:
                eq = producers[value]
                if eq.primitive is lax.dot_general_p:
                    selected.add(value)
                    break
                if eq.primitive not in (
                    lax.convert_element_type_p,
                    lax.tanh_p,
                    lax.mul_p,
                    lax.div_p,
                ):
                    break
                inputs = [v for v in eq.invars if isinstance(v, core.Var)]
                if len(inputs) != 1:
                    break
                value = inputs[0]
        # The visitor matches by signature. If two products share one
        # signature, both must be eligible before either can be split.
        allowed, blocked = set(), set()
        for x, table, scores in cls._projections(producers):
            if x.shape[-2] <= 1:
                continue
            key = x, table.aval
            if x.shape[:-1] in prompts or scores in selected:
                allowed.add(key)
            else:
                blocked.add(key)
        yield from allowed - blocked

    @staticmethod
    def match(x: Array, table: Array) -> Array:
        """Project every token to vocabulary scores.

        Args:
            x: Features with tokens on the penultimate axis.
            table: One feature vector per vocabulary entry.

        Returns:
            One score per token and vocabulary entry.
        """
        return x @ table.T

    @staticmethod
    def run(x: Array, table: Array) -> Array:
        """Compute the final position separately and preserve token order.

        Args:
            x: Token features.
            table: Vocabulary weights.

        Returns:
            All scores with the original shape.
        """
        return jnp.concatenate(
            (x[..., :-1, :] @ table.T, x[..., -1:, :] @ table.T), axis=-2
        )
