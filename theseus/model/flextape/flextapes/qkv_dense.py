"""Change the order of work in a dense projection."""

from collections.abc import Iterable, Mapping
from math import gcd, prod
from typing import Any

from jax import Array, lax
from jax.core import ShapedArray
from jax.extend import core
import jax.numpy as jnp

from theseus.model.flextape import FlexTape


class DenseProjection(FlexTape):
    r"""Find inputs to a dense layer without tracing every pair of shapes.

    A dense layer combines a token's input features into output features. For
    output $j$, it multiplies each input $x_i$ by the corresponding weight
    in column $j$ of $W$ and adds the products.

    $$
    y_j = \sum_i x_i W_{ij}
    $$

    The weight matrix needs one row per input feature. This shared matcher
    checks that relationship on the products already present in the function.
    The projection rules can then skip pairs of arrays that never multiply
    each other.

    References:
        ``flax.linen.Dense.__call__`` contracts the final input axis
        with the first axis of the weight matrix.
    """

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Read the input and weight shapes from each matrix product.

        Args:
            producers: Operations that created the values in the function.

        Yields:
            A possible input and its weight matrix.
        """
        for eq in producers.values():
            if eq.primitive is not lax.dot_general_p:
                continue
            x, w = (v.aval for v in eq.invars)
            if not isinstance(x, ShapedArray) or not isinstance(w, ShapedArray):
                continue
            if x.ndim and w.ndim == 2 and x.shape[-1] == w.shape[0]:
                yield x, w


class DenseRowsFirst(DenseProjection):
    r"""Compute a biased dense layer with the weights on the left.

    A dense layer normally computes one row of output $Y$ per token.
    The input $X$ holds one token per row. Each column of $W$ gives the
    weights for one output feature, and $b$ adds the same bias to that
    feature for every token.

    $$
    Y = XW + b = (W^\top X^\top)^\top + b
    $$

    This FlexTape puts the transposed weights on the left. Now each row
    of the product holds one feature across all tokens. The final transpose
    restores the original token order.

    The GPU divides a matrix into rectangular blocks. If the token count
    leaves the last block of rows mostly empty, swapping the axes can
    reduce wasted work. A transpose that copies data can erase the gain.

    References:
        ``flax.linen.Dense.__call__`` computes the original biased product.
        [NVIDIA's matrix multiplication guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)
        explains how partially filled blocks waste work in section 3.1.
    """

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Infer the bias length from the output width of each matrix.

        Args:
            producers: Operations that created the values in the function.

        Yields:
            The input, weights and one bias per output feature.
        """
        for x, w in super().match_inputs(producers):
            yield x, w, w.update(shape=(w.shape[1],))

    @staticmethod
    def match(x: Array, w: Array, b: Array) -> Array:
        """Find a dense projection followed by a broadcast bias.

        Args:
            x: Input features along the last axis.
            w: One column per output feature.
            b: One bias per output feature.

        Returns:
            The result of ``x @ w + b``.
        """
        y = lax.dot_general(x, w, (((x.ndim - 1,), (0,)), ((), ())))
        return y + b.reshape((1,) * (x.ndim - 1) + (b.size,))

    @staticmethod
    def run(x: Array, w: Array, b: Array) -> Array:
        """Multiply the weights by the input rows, then restore their order.

        Args:
            x: Input features along the last axis.
            w: One column per output feature.
            b: One bias per output feature.

        Returns:
            The projected features with the bias added.
        """
        rows = x.reshape(prod(x.shape[:-1]), x.shape[-1])
        y = (w.T @ rows.T).T.reshape(*x.shape[:-1], w.shape[1])
        return y + b.reshape((1,) * (x.ndim - 1) + (b.size,))


class DecodeTileSums(DenseProjection):
    r"""Project one token by summing groups of features in parallel.

    During decoding, a single token $x$ gives the GPU just one row to
    multiply by the weights $W$. This FlexTape splits its $d$ features
    into $G = \gcd(d, 32)$ equal groups. For example, 96 features form
    32 groups of three. Each group $g$ contributes a partial sum $p_{gj}$
    to output feature $j$ using only the input indices $I_g$.

    $$
    p_{gj} = \sum_{i \in I_g} x_i W_{ij},
    \qquad y_j = \sum_{g=1}^{G} p_{gj} = (xW)_j
    $$

    The GPU can compute those sums independently before adding them.
    If the compiler stores every product in memory, the extra reads and
    writes can outweigh the benefit.

    The rule uses at least float32 for products and sums, then converts
    the result back to the original output type. The new order of addition
    can change rounding when large terms cancel.

    References:
        [FlashDecoding++](https://arxiv.org/pdf/2311.01282#page=7)
        analyzes why matrix products with very few rows can waste GPU
        work. The choice of up to 32 groups is specific to this rule.
    """

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Look for projections of a single floating-point vector.

        Args:
            producers: Operations that created the values in the function.

        Yields:
            The vector and its weight matrix, after any input casts.
        """
        for x, w in super().match_inputs(producers):
            if prod(x.shape[:-1]) == 1 and jnp.issubdtype(x.dtype, jnp.floating):
                yield x, w

    @staticmethod
    def match(x: Array, w: Array) -> Array:
        """Find a projection along the last input axis.

        Args:
            x: One token's features.
            w: One column per output feature.

        Returns:
            The result of ``x @ w``.
        """
        return lax.dot_general(x, w, (((x.ndim - 1,), (0,)), ((), ())))

    @staticmethod
    def run(x: Array, w: Array) -> Array:
        """Sum products within each group before adding the groups together.

        Args:
            x: One token's features.
            w: One column per output feature.

        Returns:
            The projected token, rounded to the original product dtype.
        """
        width, outputs = w.shape
        groups = gcd(32, width)
        dtype = jnp.result_type(x, w, jnp.float32)
        token = x.squeeze(axis=tuple(range(x.ndim - 1)))
        terms = token.astype(dtype)[:, None] * w.astype(dtype)
        partials = terms.reshape(groups, width // groups, outputs).sum(1)
        result = partials.sum(0).astype(jnp.result_type(x, w))
        return result[(None,) * (x.ndim - 1)]
