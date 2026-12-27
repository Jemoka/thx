"""Replace redundant sorts of permutations."""

from collections.abc import Iterable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
from jax.extend import core

from theseus.model.flextape import FlexTape

Graph = Mapping[core.Var, core.JaxprEqn]
Inputs = Iterable[tuple[Any, ...]]


class ScoreRows(FlexTape):
    r"""Try each distinct score matrix once.

    A model can rank $N$ items separately for each of $B$ examples.
    Each row of the matrix $S$ contains one example's scores.

    $$
    S=(s_{b,i})\in\mathbb{R}^{B\times N}
    $$

    Several layers can use score matrices with the same shape and
    data type. FlexTape only needs to trace the ranking pattern once
    for those layers, even if their score values differ.
    """

    @staticmethod
    def arrays(producers: Graph, rank: int) -> Iterable[jax.core.ShapedArray]:
        """Find the distinct array shapes and dtypes a rule can try.

        Args:
            producers: The JAX operations in the function.
            rank: Number of dimensions in each candidate array.

        Returns:
            One description per distinct input type, in program order.
        """
        return dict.fromkeys(
            v.aval
            for eq in producers.values()
            for v in eq.invars
            if isinstance(v, core.Var)
            and isinstance(v.aval, jax.core.ShapedArray)
            and v.aval.ndim == rank
        )

    @staticmethod
    def _inverse(order: Array) -> Array:
        """Write the rank at each original position, once per position."""
        rows = jnp.arange(order.shape[0])[:, None]
        return (
            jnp.zeros_like(order)
            .at[rows, order]
            .set(jnp.arange(order.shape[1]), unique_indices=True)
        )

    @classmethod
    def match_inputs(cls, producers: Graph) -> Inputs:
        """Try one score matrix per distinct shape and data type.

        Args:
            producers: The JAX operations in the function.

        Yields:
            The shape and data type of each candidate score matrix.
        """
        for scores in ScoreRows.arrays(producers, 2):
            if jnp.issubdtype(scores.dtype, jnp.floating):
                yield (scores,)


class ShuffleRank(ScoreRows):
    r"""Recover each item's rank without sorting twice.

    A shuffle sorts scores $s$ and records the original position of
    each item in a list $p$. To undo the shuffle, we need the reverse
    lookup. The rank $r_j$ tells us where item $j$ ended up.

    $$
    p=\operatorname{argsort}(s),\qquad
    r=\operatorname{argsort}(p)=p^{-1},\qquad r_{p_i}=i
    $$

    The original expression sorts $p$ again to find these ranks.
    Each position appears exactly once, even when scores tie. As a
    result, this rule can write each rank to its original position
    in one pass. For example, if item 5 comes first, the rule writes
    zero at position 5.

    References:
        [MAE masking](https://github.com/facebookresearch/mae/blob/main/models_mae.py#L109-L133)
        uses the second sort to recover the original patch order.
    """

    @staticmethod
    def match(scores: Array) -> Array:
        """Sort the positions a second time to find each item’s rank.

        Args:
            scores: One row per shuffle.

        Returns:
            Each entry's rank in ascending order.
        """
        return jnp.argsort(jnp.argsort(scores, axis=1), axis=1)

    @staticmethod
    def run(scores: Array) -> Array:
        """Write each rank directly to its original position.

        Args:
            scores: One row per shuffle.

        Returns:
            The inverse of each permutation.
        """
        return ScoreRows._inverse(jnp.argsort(scores, axis=1))


class InvertOrder(ScoreRows):
    r"""Recover descending ranks while preserving the original tie order.

    The model sorts a row of $n$ scores $s$ from lowest to highest,
    records their positions in $p$, then reverses the list. The first
    item now has rank zero. When scores tie, the item with the later
    original position comes first.

    $$
    p=\operatorname{argsort}(s),\qquad
    r_{p_{n-1-i}}=i,\qquad 0\le i<n
    $$

    The model normally sorts that reversed list again to find each
    item's rank $r$. This rule writes each rank directly at the
    corresponding position. Keeping the reversal matters because
    sorting from highest to lowest could break ties differently.

    References:
        ``theseus.model.block.forking.ForkingBlock.fork`` reverses
        the score order before computing ranks.
    """

    @staticmethod
    def match(scores: Array) -> Array:
        """Find ranks by sorting the reversed indices.

        Args:
            scores: One row per ranking.

        Returns:
            Descending ranks, with later indices first on ties.
        """
        return jnp.argsort(jnp.argsort(scores, axis=-1)[:, ::-1], axis=-1)

    @staticmethod
    def run(scores: Array) -> Array:
        """Write the ranks in reverse order.

        Args:
            scores: One row per ranking.

        Returns:
            The inverse of each reversed permutation.
        """
        return ScoreRows._inverse(jnp.argsort(scores, axis=-1)[:, ::-1])


class SelectAll(ScoreRows):
    r"""Skip ranking when the requested output is every index in order.

    The model asks for the positions $p$ of the largest $n$ values
    in a row $s$ containing exactly $n$ scores. It then sorts those
    positions to put the chosen items back in their original order.

    $$
    p=\operatorname{indices}(\operatorname{top\_k}(s,n)),\qquad
    \operatorname{sort}(p)=(0,1,\ldots,n-1)
    $$

    Every position appears once, whatever the scores were. This rule
    generates the column numbers once and shares them across rows.
    It only skips reading and ranking the scores when the selection
    includes the entire row.

    References:
        ``theseus.model.block.forking.ForkingBlock.fork`` sorts
        the selected indices before looking up parents.
    """

    @staticmethod
    def match(scores: Array) -> Array:
        """Select all entries, then sort their indices.

        Args:
            scores: One row per selection.

        Returns:
            All column indices in ascending order.
        """
        return jnp.sort(jax.lax.top_k(scores, scores.shape[-1])[1], axis=-1)

    @staticmethod
    def run(scores: Array) -> Array:
        """Generate the indices without reading the scores.

        Args:
            scores: The matrix whose shape determines the indices.

        Returns:
            One copy of the column indices per row.
        """
        return jnp.broadcast_to(
            jnp.arange(scores.shape[-1], dtype=jnp.int32), scores.shape
        )
