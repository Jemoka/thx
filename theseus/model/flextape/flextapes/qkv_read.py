"""Share one input between the two projections of a gated layer."""

from collections.abc import Iterable, Mapping
from math import gcd
from typing import Any, ClassVar

import jax
from jax import Array, lax
from jax.core import ShapedArray
from jax.extend import core
import jax.numpy as jnp

from theseus.model.flextape import FlexTape


class FastReadWide(FlexTape):
    r"""Use one matrix product for both halves of a gated layer.

    A gated layer normally reads the same tokens twice. For each sequence,
    one product uses weights $G$ to compute the gate $A$. The other uses
    weights $U$ to compute the values $B$. Each row of $X$ holds one token.

    $$
    W = \begin{bmatrix} G \\ U \end{bmatrix},
    \qquad [A\; B] = XW^\top = [XG^\top\; XU^\top],
    \qquad Y = \operatorname{SiLU}(A) \odot B
    $$

    This FlexTape stacks the rows of $G$ above the rows of $U$ in $W$.
    One product now gives both $A$ and $B$, so the GPU can reuse each
    token across the two projections. As before, the layer applies SiLU
    to the gate and multiplies by the values element by element to get $Y$.

    Stacking the weights can require an extra copy. The wider product can
    also round differently from the two original products.

    References:
        [cuDNN GEMM + SwiGLU](https://docs.nvidia.com/cudnn/operations/Matmul/gemm_fusions/gemm_swiglu)
        pairs blocks of columns from one product. This rule places all
        gate columns first and leaves fusion to the compiler.
    """

    _single_token: ClassVar[bool] = False

    @staticmethod
    def _gate(values: Array) -> Array:
        """Apply SiLU to the first half and multiply by the second half."""
        left, right = jnp.split(values, 2, axis=-1)
        return jax.nn.silu(left) * right

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Try the shapes of actual products with two matrices of equal shape.

        Args:
            producers: Operations that created the values in the function.

        Yields:
            Input and weight shapes, including any leading batch axes.
        """
        for eq in producers.values():
            if eq.primitive is not lax.dot_general_p:
                continue
            a, b = (v.aval for v in eq.invars)
            if (
                not isinstance(a, ShapedArray)
                or not isinstance(b, ShapedArray)
                or a.ndim < 2
                or a.ndim != b.ndim
                or a.shape[:-2] != b.shape[:-2]
                or a.shape[-1] != b.shape[-1]
            ):
                continue
            for x, w in ((a, b), (b, a)):
                if not cls._single_token or (
                    x.shape[-2] == 1 and jnp.issubdtype(x.dtype, jnp.inexact)
                ):
                    yield x, w, w

    @staticmethod
    def match(x: Array, gate: Array, up: Array) -> Array:
        """Find the two products in a SiLU-gated layer.

        Args:
            x: Tokens with features along the last axis.
            gate: One row per gate value in each batch.
            up: A second matrix with the same shape as gate.

        Returns:
            The gate values after SiLU times the second projection.
        """
        left = jnp.einsum("...hd,...td->...th", gate, x)
        return jax.nn.silu(left) * jnp.einsum("...hd,...td->...th", up, x)

    @staticmethod
    def run(x: Array, gate: Array, up: Array) -> Array:
        """Project all tokens with one matrix per sequence.

        Args:
            x: Tokens with features along the last axis.
            gate: One row per gate value in each batch.
            up: A second matrix with the same shape as gate.

        Returns:
            The gated output for each token.
        """
        weights = jnp.concatenate((gate, up), axis=-2)
        return FastReadWide._gate(jnp.einsum("...hd,...td->...th", weights, x))


class FastReadWideVector(FastReadWide):
    r"""Compute each gate and output value as a sum of feature products.

    When a sequence has just one token $x$, both projections multiply
    that same vector by many rows of weights. This FlexTape stacks the
    gate weights above the value weights in $W$. For each row $j$, it
    multiplies the features $x_i$ by their weights and sums the products.

    $$
    z_j = \sum_i x_i W_{ji},
    \qquad [a\; b] = z,
    \qquad y = \operatorname{SiLU}(a) \odot b
    $$

    The first half $a$ of $z$ holds the gate and the second half $b$
    holds the values. The rule applies SiLU to the gate and multiplies
    the two halves element by element to obtain $y$.

    Writing out the products and sums lets the compiler combine them
    without launching two matrix products for one token. It may also
    round the products before adding them or store an extra array as
    large as $W$.

    References:
        [FlashDecoding++](https://arxiv.org/pdf/2311.01282#page=9)
        compares ways to compute a matrix–vector product during decoding.
        This rule expresses the product as a reduction in JAX.
    """

    _single_token = True

    @staticmethod
    def run(x: Array, gate: Array, up: Array) -> Array:
        """Sum the feature products for each row of the joined matrix.

        Args:
            x: One token per sequence, with shape ``(..., 1, features)``.
            gate: One row per gate value in each batch.
            up: A second matrix with the same shape as gate.

        Returns:
            The gated output with its single token axis intact.
        """
        weights = jnp.concatenate((gate, up), axis=-2)
        return FastReadWide._gate((x * weights).sum(-1)[..., None, :])


class FastReadWideTiles(FastReadWide):
    r"""Split each dot product into pieces of up to 64 input features.

    For a single token $x$, each output needs a sum over all $d$ input
    features. This FlexTape stacks the gate and value weights in $W$ and
    splits each row into pieces of $\gcd(d, 64)$ features. For row $j$,
    the GPU can compute each partial sum $p_{jk}$ independently using the
    feature indices $I_k$ in piece $k$.

    $$
    p_{jk} = \sum_{i \in I_k} W_{ji} x_i,
    \qquad z_j = \sum_k p_{jk},
    \qquad [a\; b] = z,
    \qquad y = \operatorname{SiLU}(a) \odot b
    $$

    Adding the partial sums gives $z$. Its first half $a$ holds the gate
    and its second half $b$ holds the values. The rule applies SiLU to
    the gate and multiplies the halves element by element to get $y$.

    The GPU can work on several pieces of a long row at once, but it
    needs space for the partial sums. If large positive and negative
    terms fall in different pieces, rounding can erase a small result.

    References:
        [FlashDecoding++](https://arxiv.org/pdf/2311.01282#page=7)
        discusses the limited parallelism of single-token projections.
        The choice of up to 64 features per piece is specific to this rule.
    """

    _single_token = True

    @staticmethod
    def run(x: Array, gate: Array, up: Array) -> Array:
        """Sum the partial products for each row before applying SiLU.

        Args:
            x: One token per sequence, with shape ``(..., 1, features)``.
            gate: One row per gate value in each batch.
            up: A second matrix with the same shape as gate.

        Returns:
            The gated output with its single token axis intact.
        """
        weights = jnp.concatenate((gate, up), axis=-2)
        width = x.shape[-1]
        size = gcd(width, 64)
        parts = (width // size, size)
        rows = weights.reshape(*weights.shape[:-1], *parts)
        token = x.reshape(*x.shape[:-2], *parts)
        partials = jnp.einsum("...hks,...ks->...hk", rows, token)
        return FastReadWide._gate(partials.sum(-1)[..., None, :])
