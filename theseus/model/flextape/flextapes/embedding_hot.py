"""Reduce frequent embedding rows separately from the remaining tokens."""

from collections.abc import Mapping, Iterable
from typing import Any

import jax
from jax.extend import core
import jax.numpy as jnp

from .embedding import GroupFourEmbedding, SeedEmbedding, WideEmbedding


class ReservedEmbedding(WideEmbedding):
    r"""Sum the last row separately when many tokens share a mask ID.

    In masked training, many positions can read the last row $m$ of the embedding table.
    Ordinarily every matching token ID $i_t$ sends a separate gradient $g_t$ to that same
    row.

    $$
    \nabla W_m=\sum_{t:i_t=m}g_t.
    $$

    This rule sums those gradients separately and writes the result once. Other tokens
    still add their gradients directly to their rows. The extra sum runs even when the
    batch contains no masks.

    References:
        [FBTriton](https://pytorch.org/blog/modernizing-table-batched-embeddings-with-fbtriton/)
        describes grouping embedding updates by row and treating runs
        of different lengths separately.
    """

    @staticmethod
    def _target(ids: jax.Array, size: int) -> int | jax.Array:
        """Select the last row, commonly reserved for masked tokens."""
        return size - 1

    @staticmethod
    def _rest(table: jax.Array, ids: jax.Array, rows: jax.Array) -> jax.Array:
        """Scatter all contributions except the selected row."""
        return table.at[ids].add(rows, mode="drop")

    @staticmethod
    def _sum(selected: jax.Array, rows: jax.Array) -> jax.Array:
        """Reduce the selected rows using at least float32 precision."""
        return (
            jnp.where(selected[:, None], rows, 0)
            .sum(axis=0, dtype=jnp.result_type(rows.dtype, jnp.float32))
            .astype(rows.dtype)
        )

    @classmethod
    def _accumulate(
        cls, table: jax.Array, ids: jax.Array, rows: jax.Array
    ) -> jax.Array:
        """Reduce frequent tokens in parallel and write their gradient once."""
        ids = ids.ravel()
        size = table.shape[0]
        target = cls._target(ids, size)
        selected = ids == target
        rest = jnp.where(selected, size, ids)
        return cls._rest(table, rest, rows).at[target].set(cls._sum(selected, rows))


class PadEmbedding(ReservedEmbedding):
    r"""Sum gradients for row zero separately when zero is the padding ID.

    If zero is the padding token, long stretches of padding can send hundreds of
    gradients to row zero. Here $i_t$ is the input token ID at position $t$, and $g_t$ is
    its gradient.

    $$
    \nabla W_r=\begin{cases}
    \sum_{t:i_t=0}g_t & r=0,\\
    \sum_{t:i_t=r}g_t & r\ne 0.
    \end{cases}
    $$

    The backward pass sums the gradients for ID zero separately and writes that row once.
    Every other row $r$ receives individual additions. A real token with ID zero still
    contributes. The rule looks for input token IDs so positions computed from a mask can
    use their own rule.

    References:
        ``theseus.model.models.base.GPT.embed`` performs the original token lookup.
    """

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Given the lookups, select the ones indexed by token IDs.

        Args:
            producers: Maps each result to the operation that produced it.

        Yields:
            The table and index types for lookups using input token IDs.
            This leaves positions computed from the mask to PositionZero.
        """
        for eq in producers.values():
            if eq.params.get("name") == "_take" and len(eq.invars) == 2:
                ids = eq.invars[1]
                if isinstance(ids, core.Var) and ids not in producers:
                    yield from super().match_inputs({eq.outvars[0]: eq})

    @staticmethod
    def _target(ids: jax.Array, size: int) -> int:
        """Select the first row."""
        return 0


class FrequentEmbedding(ReservedEmbedding):
    r"""Use a histogram to identify the most frequent token in this batch.

    The token that occurs most often can change between batches. This rule counts how
    many times each row $r$ appears among the IDs $i_t$. The brackets contribute one when
    the ID matches and zero otherwise.

    $$
    h=\arg\max_r\sum_t [i_t=r],\qquad \nabla W_h=\sum_{t:i_t=h}g_t.
    $$

    The backward pass adds the gradients $g_t$ for the most frequent row $h$ together
    before writing it once. This avoids competing updates to that row but requires one
    counter per vocabulary row.

    References:
        [FBTriton](https://pytorch.org/blog/modernizing-table-batched-embeddings-with-fbtriton/)
        describes grouping embedding updates by row and treating runs
        of different lengths separately.
    """

    @staticmethod
    def _target(ids: jax.Array, size: int) -> jax.Array:
        """Select the most frequently requested row."""
        return jnp.argmax(jnp.bincount(ids, length=size))


class AdaptiveEmbedding(ReservedEmbedding):
    r"""Only split out the final row when it occurs at least 32 times.

    Summing the mask gradients separately can waste work in batches with very few masks.
    This rule counts the positions $S$ that read the last row $m$. Each position $t$
    contributes a gradient $g_t$.

    $$
    \nabla W_m=\sum_{t\in S}g_t,\qquad
    \text{writes to row }m=
    \begin{cases}1 & |S|\ge 32,\\ |S| & |S|<32.\end{cases}
    $$

    Below 32 occurrences, each token updates its row directly. At 32 or more, the
    backward pass combines the gradients before writing the row. The threshold is a
    heuristic, and counting tokens adds work in either case.

    References:
        [FBTriton](https://pytorch.org/blog/modernizing-table-batched-embeddings-with-fbtriton/)
        describes grouping embedding updates by row and treating runs
        of different lengths separately.
    """

    @classmethod
    def _accumulate(
        cls, table: jax.Array, ids: jax.Array, rows: jax.Array
    ) -> jax.Array:
        """Avoid the extra reduction when few tokens use the mask row."""
        return jax.lax.cond(  # type: ignore[no-any-return]
            (ids == table.shape[0] - 1).sum() >= 32,
            lambda: ReservedEmbedding._accumulate(table, ids, rows),
            lambda: cls._rest(table, ids.ravel(), rows),
        )


class ShortEmbedding(ReservedEmbedding):
    r"""Scatter into a shorter table and append the sum for the final row.

    When a mask token occupies the last of $V$ rows, its ID falls outside a table with
    only $V-1$ rows. This rule uses that smaller table $B$ to add the gradients $g_t$ for
    token IDs $i_t$.

    $$
    B_r=\sum_{t:i_t=r}g_t\quad(0\le r<V-1),\qquad
    \nabla W=\begin{bmatrix}B\\\sum_{t:i_t=V-1}g_t\end{bmatrix}.
    $$

    JAX drops writes outside $B$. The backward pass sums the last row separately and
    appends it to $B$. This avoids changing every mask ID before the addition, although
    joining the results may allocate another table.

    References:
        ``theseus.model.models.base.GPT.embed`` performs the original token lookup.
    """

    @classmethod
    def _accumulate(
        cls, table: jax.Array, ids: jax.Array, rows: jax.Array
    ) -> jax.Array:
        """Append the last row after writing all other gradients."""
        ids = ids.ravel()
        value = cls._sum(ids == table.shape[0] - 1, rows)
        cold = table[:-1].at[ids].add(rows, mode="drop")
        return jnp.concatenate((cold, value[None, :]))


class CollapseEmbedding(ReservedEmbedding):
    r"""Replace the first mask update with the sum of all mask updates.

    Suppose positions $S$ all read the last row of the embedding table. Each position $t$
    would normally add its own gradient $g_t$. When $S$ is nonempty, this rule puts their
    total at the first matching position $a$.

    $$
    g'_t=\begin{cases}
    \sum_{j\in S}g_j & t=a,\\
    0 & t\in S\setminus\{a\},\\
    g_t & t\notin S.
    \end{cases}
    $$

    The remaining mask positions skip their writes. JAX can now add the combined gradient
    and all other token gradients in one operation. Finding the first mask requires an
    extra pass over the IDs.

    References:
        ``theseus.model.models.base.GPT.embed`` performs the original token lookup.
    """

    @classmethod
    def _accumulate(
        cls, table: jax.Array, ids: jax.Array, rows: jax.Array
    ) -> jax.Array:
        """Send the entire sum to the first matching token."""
        ids = ids.ravel()
        selected = ids == table.shape[0] - 1
        value = cls._sum(selected, rows)
        first = selected & (jnp.arange(ids.size) == jnp.argmax(selected))
        dest = jnp.where(selected & ~first, table.shape[0], ids)
        return table.at[dest].add(jnp.where(first[:, None], value, rows), mode="drop")


class ReservedSeedEmbedding(ReservedEmbedding):
    r"""Sum the mask row separately and seed all other rows before addition.

    Mask tokens can account for many writes to the last row $m$, while other tokens may
    appear only once. Let $S_r$ be the positions reading row $r$ and $g_t$ the gradient
    at position $t$.

    $$
    \nabla W_m=\sum_{t\in S_m}g_t,\qquad
    \nabla W_r=g_{a_r}+\sum_{t\in S_r\setminus\{a_r\}}g_t\quad(r\ne m).
    $$

    The rule writes one sum for all masks. For each other used row, it writes the first
    gradient at position $a_r$ directly and adds any later gradients. Tokens that appear
    once need no addition. Remembering the first positions costs extra memory.

    References:
        [FBTriton](https://pytorch.org/blog/modernizing-table-batched-embeddings-with-fbtriton/)
        describes grouping embedding updates by row and treating runs
        of different lengths separately.
    """

    @staticmethod
    def _rest(table: jax.Array, ids: jax.Array, rows: jax.Array) -> jax.Array:
        """Initialize the remaining rows from their first contribution."""
        return SeedEmbedding._accumulate(table, ids, rows)


class ReservedGroupEmbedding(ReservedEmbedding):
    r"""Sum the mask row separately and group other tokens four at a time.

    After combining the gradients for mask ID $m$, many ordinary token IDs $i_t$ may
    still repeat. This rule sorts the remaining tokens with their gradients $g_t$ and
    examines groups of four.

    $$
    \nabla W_m=\sum_{t:i_t=m}g_t,\qquad
    \Delta W_r=\sum_{t\in q}g_t\quad(|q|=4,\ r\ne m).
    $$

    When all positions in group $q$ read the same row $r$, one sum replaces four writes.
    Mixed groups still need individual additions. Sorting can outweigh the savings when
    most ordinary tokens are distinct.

    References:
        [RecD](https://proceedings.mlsys.org/paper_files/paper/2023/file/f9b15fec25182f2d70af68a39546d60e-Paper-mlsys2023.pdf)
        removes duplicate recommendation features. This rule
        combines duplicate contributions during backpropagation.
    """

    @staticmethod
    def _rest(table: jax.Array, ids: jax.Array, rows: jax.Array) -> jax.Array:
        """Group the remaining rows before addition."""
        return GroupFourEmbedding._accumulate(table, ids, rows)


class AnchorEmbedding(WideEmbedding):
    r"""Reduce repeats of the first token in each sequence together.

    A repeated token can be common within one sequence and rare elsewhere. This rule uses
    the first ID $a_b$ of each sequence $b$ as a candidate. For each position $t$, it
    checks whether the token ID $i_{b,t}$ matches that candidate.

    $$
    a_b=i_{b,0},\qquad \Delta W_{a_b}=\sum_{t:i_{b,t}=a_b}g_{b,t}.
    $$

    The backward pass combines the matching gradients $g_{b,t}$ into one update per
    sequence. This avoids counting every vocabulary ID. It saves little when the first
    token rarely repeats, and different sequences may still write to the same row.

    References:
        [RecD](https://proceedings.mlsys.org/paper_files/paper/2023/file/f9b15fec25182f2d70af68a39546d60e-Paper-mlsys2023.pdf)
        removes duplicate recommendation features. This rule
        combines duplicate contributions during backpropagation.
    """

    @staticmethod
    def _accumulate(table: jax.Array, ids: jax.Array, rows: jax.Array) -> jax.Array:
        """Sum each sequence's anchor and scatter all other tokens."""
        length = ids.shape[-1] if ids.ndim else 1
        keys = ids.reshape(-1, length)
        values = rows.reshape(*keys.shape, rows.shape[-1])
        first = keys[:, 0]
        same = keys == first[:, None]
        totals = jnp.where(same[..., None], values, 0).sum(
            1, dtype=jnp.result_type(rows.dtype, jnp.float32)
        )
        rest = jnp.where(same, table.shape[0], keys)
        return (
            table.at[rest]
            .add(values, mode="drop")
            .at[first]
            .add(totals.astype(rows.dtype), mode="drop")
        )


class PopularEmbedding(ReservedEmbedding):
    r"""Use a matrix product for up to 32 frequent vocabulary rows.

    When several tokens occur frequently, each can attract many simultaneous writes. This
    rule counts IDs and selects up to 32 of the most frequent. For each selected row $r$,
    matrix $M$ has a one at position $t$ if token ID $i_t$ matches, and a zero otherwise.

    $$
    M_{r,t}=[i_t=r],\qquad (\nabla W)_r=(MG)_r.
    $$

    Multiplying $M$ by the incoming gradients $G$ adds up all matching vectors for each
    selected row. The counters and matrix take space. Gradients containing infinities or
    NaNs go through ordinary addition so a zero in $M$ cannot spread them to unrelated
    rows.

    References:
        [SparseTransX](https://proceedings.mlsys.org/paper_files/paper/2025/file/36e2967f87c3362e37cf988781a887ad-Paper-Conference.pdf)
        uses sparse matrix products for embedding operations. This rule
        uses a small dense membership matrix.
    """

    @classmethod
    def _accumulate(
        cls, table: jax.Array, ids: jax.Array, rows: jax.Array
    ) -> jax.Array:
        """Keep nonfinite updates out of the dense product to isolate their effects."""
        ids = ids.ravel()
        size = table.shape[0]
        _, tokens = jax.lax.top_k(jnp.bincount(ids, length=size), min(32, size))
        finite = jnp.all(jnp.isfinite(rows), axis=-1)
        active = (tokens[:, None] == ids[None, :]) & finite[None, :]
        sums = jnp.matmul(
            active.astype(rows.dtype),
            jnp.where(finite[:, None], rows, 0),
            preferred_element_type=jnp.result_type(rows.dtype, jnp.float32),
        )
        rest = jnp.where(active.any(axis=0), size, ids)
        return cls._rest(table, rest, rows).at[tokens].add(sums.astype(rows.dtype))


class PopularGroupEmbedding(PopularEmbedding, ReservedGroupEmbedding):
    r"""Group the remaining tokens after summing the most frequent rows.

    This rule counts token IDs $i_t$ and selects up to 32 frequent IDs $H$. Each row of
    $M$ marks the positions that use one selected ID. Multiplying by the incoming
    gradients $G$ gives one sum per selected ID.

    $$
    M_{r,t}=[i_t=r]\quad(r\in H),\qquad
    \nabla W_H=MG,\qquad
    \Delta W_s=\sum_{t\in q}G_t\quad(s\notin H).
    $$

    Less frequent IDs can repeat too. The backward pass sorts them and combines the
    gradients of any group $q$ of four equal IDs $s$. Mixed groups update individually.
    The extra sort buys fewer writes only when enough duplicates remain.

    References:
        [SparseTransX](https://proceedings.mlsys.org/paper_files/paper/2025/file/36e2967f87c3362e37cf988781a887ad-Paper-Conference.pdf)
        uses sparse matrix products for embedding operations. This rule
        uses a small dense membership matrix.
    """
