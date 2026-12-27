"""Simplify selection when only one expert handles each token."""

from collections.abc import Iterable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
from jax.extend import core

from theseus.model.flextape import FlexTape


class SelectOne(FlexTape):
    r"""Find one winning expert using argmax for finite router scores.

    When the router sends a token to one expert, it only needs the largest score
    in the row $x$ and its position $i$. The earliest position wins a tie.

    $$
    i=\min\operatorname*{argmax}_j x_j,\qquad
    \operatorname{TopK}(x,1)=(x_i,i).
    $$

    The usual selection handles any number of winners. This FlexTape asks JAX
    for the position of the maximum and reads the score there. The compiler can
    implement the search as a single reduction across the row. Nonfinite scores
    and signed zeros may give a different ordering.

    References:
        ``theseus.model.moe.base.MoE._select_experts`` selects
        experts by score and normalizes the winning scores.
    """

    @staticmethod
    def match(x: Array) -> tuple[Array, Array]:
        """Find a top-one selection.

        Args:
            x: Scores along the last axis.

        Returns:
            The largest score and its position.
        """
        values, ids = jax.lax.top_k(x, 1)
        return values, ids

    @staticmethod
    def run(x: Array) -> tuple[Array, Array]:
        """Read the winner by its position.

        Args:
            x: Scores along the last axis.

        Returns:
            The largest score and its position.
        """
        ids = jnp.argmax(x, -1, keepdims=True).astype(jnp.int32)
        return jnp.take_along_axis(x, ids, axis=-1), ids


class CountWinners(FlexTape):
    r"""Count first-pass winners before applying the balancing bias.

    The router first counts how many tokens would go to each expert. It uses
    those counts to adjust scores before choosing again. If many tokens favor
    the same expert, they can all try to update the same counter.

    Token $t$ gives expert $e$ a score $x_{te}$. The first winner is $i_t$, and
    the total for each expert is $n_e$.

    $$
    i_t=\operatorname*{argmax}_e x_{te},\qquad
    n_e=\sum_t\mathbf{1}[i_t=e].
    $$

    This FlexTape gives each token a row with a one at the winning expert and
    zeros elsewhere. Summing the columns avoids competing writes to the counters
    but uses a larger temporary array. The rule assumes finite scores and that
    both selection methods break ties the same way.

    References:
        [Loss-free balancing](https://arxiv.org/abs/2408.15664) explains
        how expert load informs the selection bias. This rule changes only
        the first count in a batch, without updating persistent state.
    """

    @staticmethod
    def match(x: Array) -> Array:
        """Count how many tokens would go to each expert before adjusting scores.

        Args:
            x: One row of expert scores per token.

        Returns:
            The number of tokens won by each expert.
        """
        ids = jax.lax.top_k(x, 1)[1]
        return jnp.bincount(ids.reshape(-1), length=x.shape[-1])

    @staticmethod
    def run(x: Array) -> Array:
        """Sum a one-hot indicator for each winning expert.

        Args:
            x: One row of expert scores per token.

        Returns:
            The number of tokens won by each expert.
        """
        ids = jnp.argmax(x, -1).reshape(-1)
        return jax.nn.one_hot(ids, x.shape[-1], dtype=jnp.int32).sum(0)


class SingletonSoftmax(FlexTape):
    r"""Skip normalization for a single finite score.

    The router uses softmax to make a token's weights sum to one. When only one
    expert wins, its finite score $x$ receives the full weight regardless of its
    value.

    $$
    \operatorname{softmax}([x])_1=\frac{\exp(x)}{\exp(x)}=1.
    $$

    This FlexTape checks whether the score is finite and returns one directly in
    that case. JAX can skip the exponential and the sum. Nonfinite scores still
    give NaN, but their gradients can differ.

    References:
        ``theseus.model.moe.base.MoE._select_experts`` selects
        experts by score and normalizes the winning scores.
    """

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Find arrays with exactly one score per row.

        Args:
            producers: The operations that produced each array.

        Returns:
            Floating-point arrays whose last dimension is one.
        """
        return (
            (v.aval,)
            for eq in producers.values()
            for v in eq.invars
            if isinstance(v.aval, jax.core.ShapedArray)
            and v.aval.shape[-1:] == (1,)
            and jnp.issubdtype(v.aval.dtype, jnp.floating)
        )

    @staticmethod
    def match(x: Array) -> Array:
        """Find a softmax of one score.

        Args:
            x: A single score per row.

        Returns:
            Its normalized weight.
        """
        return jax.nn.softmax(x, axis=-1)

    @staticmethod
    def run(x: Array) -> Array:
        """Assign full weight to every finite score.

        Args:
            x: A single score per row.

        Returns:
            One for finite scores and NaN otherwise.
        """
        return jnp.where(jnp.isfinite(x), jnp.ones_like(x), jnp.full_like(x, jnp.nan))
