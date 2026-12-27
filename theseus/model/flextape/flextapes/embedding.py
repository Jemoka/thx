"""Alternative ways to sum gradients for repeated embedding rows."""

from collections.abc import Iterable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax.extend import core

from theseus.model.flextape import FlexTape


class WideEmbedding(FlexTape):
    r"""Add gradients in at least float32 before casting back to the table dtype.

    Each token reads one vector from embedding table $W$. At position $t$, the token ID
    $i_t$ selects that vector. If several tokens read row $r$, the backward pass must add
    their gradients $g_t$ together.

    $$
    y_t=W_{i_t},\qquad \nabla W_r=\sum_{t:i_t=r}g_t.
    $$

    Adding many small gradients directly into a BF16 table can lose precision at every
    addition. This rule accumulates in at least float32, then rounds each row once to the
    table dtype. The wider temporary table uses more memory.

    The embedding rules are alternatives for the same lookup. Changing the order of
    addition can change rounding. Their custom backward passes support reverse-mode
    differentiation.

    References:
        [JAX issue 38806](https://github.com/jax-ml/jax/issues/38806)
        reports GPU performance differences for float32 indexed addition.
        The cost depends on the device and compiler.
    """

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Given the operations, find table and index pairs used by take.

        Args:
            producers: Maps each result to the operation that produced it.

        Yields:
            The type of each embedding matrix and its integer indices.
        """
        for eq in producers.values():
            if eq.params.get("name") != "_take" or len(eq.invars) != 2:
                continue
            table, ids = (v.aval for v in eq.invars)
            if (
                isinstance(table, jax.core.ShapedArray)
                and isinstance(ids, jax.core.ShapedArray)
                and table.ndim == 2
                and table.size
                and ids.size
                and jnp.issubdtype(table.dtype, jnp.floating)
                and jnp.issubdtype(ids.dtype, jnp.integer)
            ):
                yield table, ids

    @staticmethod
    def match(table: jax.Array, ids: jax.Array) -> jax.Array:
        """Find an embedding lookup along the first axis.

        Args:
            table: One vector per token.
            ids: Row numbers to read.

        Returns:
            One vector for each index.
        """
        return jnp.take(table, ids, axis=0)

    @classmethod
    def run(cls, table: jax.Array, ids: jax.Array) -> jax.Array:
        """Read the original vectors and combine repeated rows during backpropagation.

        Args:
            table: One vector per token.
            ids: Row numbers to read.

        Returns:
            The vectors selected by the original lookup.
        """
        size = table.shape[0]

        @jax.custom_vjp
        def lookup(w: jax.Array, index: jax.Array) -> jax.Array:
            """Read rows without changing inference."""
            return jnp.take(w, index, axis=0)

        def forward(w: jax.Array, index: jax.Array) -> tuple[jax.Array, Any]:
            """Wrap valid negative indices and discard out-of-range gradients."""
            if jnp.issubdtype(index.dtype, jnp.unsignedinteger):
                index = jnp.minimum(
                    index.astype(jnp.result_type(index.dtype, jnp.uint32)), size
                )
            rows = index.astype(jnp.int64 if index.dtype.itemsize > 4 else jnp.int32)
            rows = jnp.where(rows < 0, rows + size, rows)
            rows = jnp.where((rows >= 0) & (rows < size), rows, size)
            return cls._prepare(w, rows)

        def backward(saved: Any, grad: jax.Array) -> tuple[jax.Array, None]:
            """Return a dense gradient for the table and none for integer indices."""
            zeros = jnp.zeros((size, grad.shape[-1]), grad.dtype)
            return cls._accumulate(zeros, saved, grad.reshape(-1, grad.shape[-1])), None

        lookup.defvjp(forward, backward)
        return lookup(table, ids)

    @staticmethod
    def _prepare(table: jax.Array, ids: jax.Array) -> tuple[jax.Array, Any]:
        """Keep the row numbers needed to distribute the gradient."""
        return jnp.take(table, ids, axis=0), ids

    @staticmethod
    def _accumulate(table: jax.Array, ids: jax.Array, rows: jax.Array) -> jax.Array:
        """Widen each gradient before adding it to the destination row."""
        dtype = jnp.result_type(rows.dtype, jnp.float32)
        return (
            table.astype(dtype)
            .at[ids.ravel()]
            .add(rows.astype(dtype), mode="drop")
            .astype(rows.dtype)
        )


class SeedEmbedding(WideEmbedding):
    r"""Write the first contribution directly, then add the remaining ones.

    The gradient of embedding row $r$ starts at zero. Usually every occurrence of the
    token adds its gradient to that row, even the first. This rule finds the first
    position $a_r$ where the token ID $i_t$ equals $r$.

    $$
    a_r=\min\{t:i_t=r\},\qquad
    \nabla W_r=g_{a_r}+\sum_{t>a_r:\,i_t=r}g_t.
    $$

    The backward pass writes the first gradient $g_{a_r}$ directly, then adds the
    remaining gradients $g_t$. This saves one addition per distinct token. Finding the
    first positions needs one extra integer per vocabulary row.

    References:
        [FBTriton](https://pytorch.org/blog/modernizing-table-batched-embeddings-with-fbtriton/)
        describes grouping embedding updates by row and treating runs
        of different lengths separately.
    """

    @staticmethod
    def _seed(
        table: jax.Array, ids: jax.Array, rows: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Choose the first occurrence of each row as its initial value."""
        size = table.shape[0]
        index = jnp.arange(ids.size)
        first = jnp.full((size,), ids.size).at[ids].min(index, mode="drop")
        leader = first.at[ids].get(mode="fill", fill_value=-1) == index
        initial = table.at[jnp.where(leader, ids, size)].set(rows, mode="drop")
        return initial, jnp.where(leader, size, ids)

    @classmethod
    def _accumulate(
        cls, table: jax.Array, ids: jax.Array, rows: jax.Array
    ) -> jax.Array:
        """Add each remaining occurrence to the initialized table."""
        table, rest = cls._seed(table, ids.ravel(), rows)
        return table.at[rest].add(rows, mode="drop")


class GroupFourEmbedding(WideEmbedding):
    r"""Sort the tokens and combine each group of four equal row numbers.

    Repeated tokens can make many threads update the same embedding row at once. This
    rule sorts the token IDs $i_t$ and their gradients $g_t$ together, then examines four
    consecutive entries at a time.

    $$
    i_k=i_{k+1}=i_{k+2}=i_{k+3}=r
    \quad\Longrightarrow\quad \Delta W_r=\sum_{j=0}^{3}g_{k+j}.
    $$

    If all four IDs starting at sorted position $k$ equal $r$, the backward pass adds one
    vector to row $r$ of the embedding gradient. Mixed groups still need four updates, so
    sorting may cost more than it saves when IDs rarely repeat.

    References:
        [RecD](https://proceedings.mlsys.org/paper_files/paper/2023/file/f9b15fec25182f2d70af68a39546d60e-Paper-mlsys2023.pdf)
        removes duplicate recommendation features. This rule
        combines duplicate contributions during backpropagation.
    """

    @staticmethod
    def _sort(ids: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Return sorted row numbers paired with their original offsets."""
        return jax.lax.sort_key_val(ids.ravel(), jnp.arange(ids.size), is_stable=False)

    @classmethod
    def _accumulate(
        cls, table: jax.Array, ids: jax.Array, rows: jax.Array
    ) -> jax.Array:
        """Reorder gradients with their row numbers before adding them."""
        keys, order = cls._sort(ids)
        return cls._groups(table, keys, rows[order])

    @staticmethod
    def _groups(table: jax.Array, keys: jax.Array, rows: jax.Array) -> jax.Array:
        """Add mixed groups individually and write one sum per uniform group."""
        size = table.shape[0]
        tail = (-keys.size) % 4
        ids = jnp.pad(keys, (0, tail), constant_values=size).reshape(-1, 4)
        values = jnp.pad(rows, ((0, tail), (0, 0))).reshape(-1, 4, rows.shape[-1])
        # A group can span two independently sorted sequences.
        same = jnp.all(ids == ids[:, :1], axis=1)
        totals = values.sum(
            axis=1, dtype=jnp.result_type(rows.dtype, jnp.float32)
        ).astype(rows.dtype)
        singles = jnp.where(same[:, None], size, ids)
        partial = jnp.where(same, ids[:, 0], size)
        table = table.at[singles].add(values, mode="drop")
        return table.at[partial].add(totals, mode="drop")


class SequenceEmbedding(GroupFourEmbedding):
    r"""Sort within each sequence before grouping its repeated tokens.

    Sorting a whole batch can move gradients between sequences. This rule sorts each
    sequence $b$ independently. The index $p_b(t)$ tells us which original column
    supplied the token ID and gradient at sorted column $t$.

    $$
    (i'_{b,t},g'_{b,t})=(i_{b,p_b(t)},g_{b,p_b(t)}).
    $$

    The backward pass groups the reordered gradients in fours. A group can straddle two
    sequences, so equal IDs at the ends need not imply equal IDs in the middle. The rule
    checks all four before combining the writes.

    References:
        [RecD](https://proceedings.mlsys.org/paper_files/paper/2023/file/f9b15fec25182f2d70af68a39546d60e-Paper-mlsys2023.pdf)
        removes duplicate recommendation features. This rule
        combines duplicate contributions during backpropagation.
    """

    @staticmethod
    def _sort(ids: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Keep the token order local to each sequence."""
        ids = jnp.atleast_1d(ids)
        keys, order = jax.lax.sort_key_val(
            ids, jnp.arange(ids.size).reshape(ids.shape), dimension=-1, is_stable=False
        )
        return keys.ravel(), order.ravel()


class SeedGroupedEmbedding(GroupFourEmbedding, SeedEmbedding):
    r"""Seed each destination once, then group the remaining contributions.

    When one token occurs five times, this rule can write its first gradient and add the
    other four together. For each row $r$, $a_r$ is its first position. After sorting the
    remaining IDs, $Q_r$ contains groups of four that all name row $r$, and $L_r$
    contains its leftover positions.

    $$
    \nabla W_r=g_{a_r}+
    \sum_{q\in Q_r}\sum_{t\in q}g_t+\sum_{t\in L_r}g_t.
    $$

    Each $g_t$ is the incoming gradient at position $t$. The first gradient initializes
    the row, each complete group contributes one addition, and leftover gradients arrive
    individually. This saves writes at the cost of finding first occurrences and sorting.

    References:
        [FBTriton](https://pytorch.org/blog/modernizing-table-batched-embeddings-with-fbtriton/)
        describes grouping embedding updates by row and treating runs
        of different lengths separately.
    """

    @classmethod
    def _accumulate(
        cls, table: jax.Array, ids: jax.Array, rows: jax.Array
    ) -> jax.Array:
        """Remove the first occurrence before sorting."""
        table, rest = cls._seed(table, ids.ravel(), rows)
        return super()._accumulate(table, rest, rows)
