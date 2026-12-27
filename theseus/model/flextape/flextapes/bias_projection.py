"""Alternative matrix products for scoring a single token."""

import math
from collections.abc import Iterable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax.extend import core

from theseus.model.flextape import FlexTape


class TokenProjection(FlexTape):
    r"""Recognize a projection that scores one token at a time.

    A language model scores each possible next token by comparing its
    weights with the current token's features $x$. The model converts
    each row of the weight table $W$ to the data type $p$ of $x$.
    For each candidate $i$, the score $s_i$ sums the products of
    corresponding features $j$.

    $$
    s_i = \sum_j x_j \operatorname{cast}_p(W_{ij}).
    $$

    During generation the model may process one token from one sequence.
    Even then, $x$ can have separate batch and sequence axes of length one.
    The rules below use a single vector for the calculation and restore
    those axes on the result. They leave larger batches unchanged.

    References:
        ``theseus.model.models.base.GPT.unembed`` computes these scores
        using the transposed vocabulary table.
    """

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Try only products that read a single feature vector.

        Args:
            producers: Maps each result to the operation that produced it.

        Yields:
            A token's features and a matrix with one column per feature.
        """
        for x, table in super().match_inputs(producers):
            if not isinstance(x, jax.core.ShapedArray) or not isinstance(
                table, jax.core.ShapedArray
            ):
                continue
            if (
                x.ndim >= 1
                and math.prod(x.shape[:-1]) == 1
                and table.ndim == 2
                and table.shape[1] == x.shape[-1]
                and jnp.issubdtype(x.dtype, jnp.floating)
                and jnp.issubdtype(table.dtype, jnp.floating)
            ):
                yield x, table

    @staticmethod
    def match(x: jax.Array, table: jax.Array) -> jax.Array:
        """Compute one score per table row.

        Args:
            x: One feature vector, optionally with leading singleton axes.
            table: A matrix whose rows have the same width as x.

        Returns:
            Scores in the dtype of x, with its leading axes preserved.
        """
        return x @ table.astype(x.dtype).T


class ReverseTokenProjection(TokenProjection):
    r"""Read the weight matrix in its original orientation.

    The model usually transposes the vocabulary table and multiplies it
    by a row of token features. For a single token, the same scores can
    be computed in the other order. Here $x$ is a column of features and
    $W$ is the table converted to the data type of $x$.

    $$
    (x^\top W^\top)^\top = W x.
    $$

    This FlexTape places $W$ on the left and treats $x$ as a vector.
    The compiler can read one weight row per score without explicitly
    transposing the table. The result keeps the original batch and sequence
    axes. If the compiler already removes the transpose, there may be no
    work to save. Changing the product can also change rounding.

    References:
        ``theseus.model.models.base.GPT.unembed`` uses the original
        orientation. This rule reverses the operands for one token.
    """

    @staticmethod
    def run(x: jax.Array, table: jax.Array) -> jax.Array:
        """Use the feature vector as the right operand.

        Args:
            x: The features of one token.
            table: One row of weights per score.

        Returns:
            One score per row, with the leading axes of x.
        """
        scores = table.astype(x.dtype) @ x.reshape(-1)
        return scores.reshape(*x.shape[:-1], table.shape[0])


class SplitTokenProjection(TokenProjection):
    r"""Compute four partial dot products per score, then add them.

    A single token needs one dot product with each vocabulary row. This
    FlexTape divides the token vector $x$ and weight row $w_i$ into four
    equal parts. The superscript $k$ selects the same part of each vector.
    The rule computes a partial score $a_{ik}$ for each part and adds the
    four results to get score $s_i$. Both the weights and the final score
    use the data type $p$ of $x$.

    $$
    a_{ik} = \left\langle x^{(k)}, w_i^{(k)} \right\rangle,
    \qquad
    s_i = \operatorname{cast}_p\left(\sum_{k=1}^{4} a_{ik}\right).
    $$

    The compiler can work on all four parts at once and may convert weights
    as it reads them. Each row now needs four partial scores and a final
    sum, all in at least float32. When the feature count is not divisible
    by four, the rule uses the original dot product.

    Warning:
        The different summation order can change rounding and sampled tokens.

    References:
        [CUTLASS](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)
        describes splitting a dot product along its summation axis. This
        rule expresses four such parts using JAX.
    """

    @staticmethod
    def run(x: jax.Array, table: jax.Array) -> jax.Array:
        """Split each row into four equally sized parts.

        Args:
            x: The features of one token.
            table: One row of weights per score.

        Returns:
            Scores accumulated in at least float32 and rounded to x's dtype.
            Rows that cannot be divided evenly use the original product.
        """
        rows, width = table.shape
        if width % 4:
            return SplitTokenProjection.match(x, table)
        parts = x.reshape(4, width // 4)
        weights = table.astype(x.dtype).reshape(rows, 4, width // 4)
        scores = jnp.einsum(
            "sk,vsk->sv",
            parts,
            weights,
            preferred_element_type=jnp.promote_types(x.dtype, jnp.float32),
        ).sum(0)
        return scores.astype(x.dtype).reshape(*x.shape[:-1], rows)


class ReduceTokenProjection(TokenProjection):
    r"""Round each weight as it is read, then sum products along each row.

    Scoring just one token can require a second copy of the vocabulary
    table $W$ if the model converts every weight to the data type of
    the token features $x$. This FlexTape expresses each score $s_i$ as
    a sum of products over features $j$. Here $R$ rounds a value to the
    data type of $x$.

    $$
    s_i = R\left(\sum_j x_j \, R(W_{ij})\right).
    $$

    For a float32 table and bfloat16 features, the rule rounds each
    weight to eight exponent bits and seven fraction bits. The rounded
    value stays in float32 for the multiplication and sum. The compiler
    can combine these operations and avoid storing a converted table.
    If it stores the products instead, they can use more memory.

    Warning:
        Rounding differences can change scores and sampled tokens.

    References:
        [JAX](https://docs.jax.dev/en/latest/_autosummary/jax.lax.reduce_precision.html)
        documents the rounding operation. ``theseus.model.models.base.GPT.unembed``
        supplies the original table cast and matrix product.
    """

    @staticmethod
    def run(x: jax.Array, table: jax.Array) -> jax.Array:
        """Multiply corresponding features before summing each row.

        Args:
            x: The features of one token.
            table: One row of weights per score.

        Returns:
            One score per row, rounded to the dtype of x.
        """
        dtype = jnp.promote_types(x.dtype, jnp.float32)
        if x.dtype == jnp.bfloat16 and table.dtype == jnp.float32:
            # BF16 keeps eight exponent bits and seven fraction bits.
            weights = jax.lax.reduce_precision(table, 8, 7)
        else:
            weights = table.astype(x.dtype).astype(dtype)
        scores = (weights * x.reshape(-1).astype(dtype)).sum(1)
        return scores.astype(x.dtype).reshape(*x.shape[:-1], table.shape[0])
