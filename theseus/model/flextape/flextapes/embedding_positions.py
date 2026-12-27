"""Reduce gradients for learned positions shared across sequences."""

from collections.abc import Iterable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax.extend import core

from .embedding import WideEmbedding
from .embedding_hot import PadEmbedding


class LearnedPositions(WideEmbedding):
    r"""Broadcast consecutive position vectors when every sequence is full.

    GPT counts real tokens to look up a vector in the learned position table $P$. In
    sequence $b$, the mask $m_{b,t}$ is one for a real token at column $t$ and zero for
    padding. The first real token uses row zero.

    $$
    p_{b,t}=\max\left(0,\sum_{j=0}^{t}m_{b,j}-1\right),\qquad
    y_{b,t}=P_{p_{b,t}}.
    $$

    If every token is real, all sequences read exactly the same rows in order. This rule
    shares one slice of $P$ across the batch, avoiding a separate lookup for each token.
    If the mask contains any padding, the whole batch uses the original calculation.

    References:
        ``theseus.model.models.base.GPT.positions`` computes the original
        positions from a padding mask.
    """

    NICE = -1  # Match the full position calculation before individual lookups.

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Given the lookups, find masks that could have produced their positions.

        Args:
            producers: Maps each result to the operation that produced it.

        Yields:
            A position table and a matching mask, described by shape and dtype.
        """
        masks = {
            v.aval
            for eq in producers.values()
            for v in eq.invars
            if isinstance(v, core.Var)
            and isinstance(v.aval, jax.core.ShapedArray)
            and v.aval.ndim == 2
            and v.aval.dtype == jnp.bool_
        }
        for table, ids in super().match_inputs(producers):
            for mask in masks:
                if mask.shape == ids.shape and table.shape[0] >= mask.shape[-1]:
                    yield table, mask

    @staticmethod
    def _positions(mask: jax.Array) -> jax.Array:
        """Count real tokens from zero and assign leading padding to row zero."""
        return jnp.maximum(
            jnp.cumsum(mask.astype(jnp.bool_), axis=-1, dtype=jnp.int32) - 1, 0
        )

    @staticmethod
    def match(table: jax.Array, ids: jax.Array) -> jax.Array:
        """Find a lookup by the cumulative count of real tokens.

        Args:
            table: One learned vector per position.
            ids: A Boolean mask with true entries for actual tokens.

        Returns:
            A position vector for every slot, including padding.
        """
        return jnp.take(table, LearnedPositions._positions(ids), axis=0)

    @classmethod
    def run(cls, table: jax.Array, ids: jax.Array) -> jax.Array:
        """Share the position vectors across sequences when no token is padded.

        Args:
            table: One learned vector per position.
            ids: A Boolean mask with true entries for actual tokens.

        Returns:
            The same vectors as the original position lookup.
        """
        return jax.lax.cond(  # type: ignore[no-any-return]
            jnp.all(ids),
            lambda: jnp.broadcast_to(
                table[: ids.shape[1]], (*ids.shape, table.shape[1])
            ),
            lambda: cls.match(table, ids),
        )


class PositionZero(LearnedPositions):
    r"""Sum the contributions to position zero outside the regular scatter.

    With left padding, every leading padding slot and the first real token use position
    zero. In sequence $b$, the count $c_{b,t}$ of real tokens through column $t$ is at
    most one for all these slots.

    $$
    \nabla P_0=\sum_{b,t:\,c_{b,t}\le 1}g_{b,t}.
    $$

    Usually all these slots add their gradients $g_{b,t}$ to the same row of position
    table $P$. This rule sums them first and writes that row once. Other positions update
    normally. The extra sum still runs on batches without padding.

    References:
        ``theseus.model.models.base.GPT.positions`` computes the original
        positions from a padding mask.
    """

    @classmethod
    def run(cls, table: jax.Array, ids: jax.Array) -> jax.Array:
        """Keep the original positions for backpropagation.

        Args:
            table: One learned vector per position.
            ids: A Boolean mask with true entries for actual tokens.

        Returns:
            One vector per slot in each sequence.
        """
        return PadEmbedding.run(table, cls._positions(ids))


class PaddedPositions(LearnedPositions):
    r"""Multiply a token membership matrix by the incoming gradients.

    Different sequences often read the same position vector. During backpropagation,
    their gradients all update the same row of the position table $P$. This rule numbers
    tokens across the batch by $t$. A one in matrix $M$ means token $t$ uses position
    $p_t=r$.

    $$
    M_{r,t}=[p_t=r],\qquad \nabla P=MG.
    $$

    Multiplying $M$ by the incoming gradients $G$ sums the vectors for each position
    without competing writes. Unused rows receive zeros. The size of $M$ grows
    quadratically with sequence length. If the product contains infinities or NaNs, the
    rule uses ordinary indexed addition.

    References:
        [SparseTransX](https://proceedings.mlsys.org/paper_files/paper/2025/file/36e2967f87c3362e37cf988781a887ad-Paper-Conference.pdf)
        uses sparse matrix products for embedding operations. This rule
        uses a small dense membership matrix.
    """

    @staticmethod
    def _lookup(table: jax.Array, positions: jax.Array) -> jax.Array:
        """Read one position vector per token."""
        return jnp.take(table, positions, axis=0)

    @classmethod
    def run(cls, table: jax.Array, ids: jax.Array) -> jax.Array:
        """Read the position vectors and defer summing gradients to backpropagation.

        Args:
            table: One learned vector per position.
            ids: A Boolean mask with true entries for actual tokens.

        Returns:
            A position vector for every entry in the mask.
        """

        @jax.custom_vjp
        def read(w: jax.Array, mask: jax.Array) -> jax.Array:
            """Read the selected positions."""
            return cls._lookup(w, cls._positions(mask))

        def forward(w: jax.Array, mask: jax.Array) -> tuple[jax.Array, jax.Array]:
            """Keep only the mask or the selected row numbers."""
            positions = cls._positions(mask)
            return cls._lookup(
                w, positions
            ), mask if cls is ShiftedPositions else positions

        def backward(saved: jax.Array, grad: jax.Array) -> tuple[jax.Array, None]:
            """Combine contributions across the batch and pad unused table rows."""
            zeros = jnp.zeros(table.shape, grad.dtype)
            return cls._reduce(zeros, saved, grad), None

        read.defvjp(forward, backward)
        return read(table, ids)

    @staticmethod
    def _reduce(table: jax.Array, ids: jax.Array, grad: jax.Array) -> jax.Array:
        """Use one row of the product per position, isolating any nonfinite inputs."""
        length = ids.shape[1]
        member = ids.ravel()[None, :] == jnp.arange(length)[:, None]
        rows = jnp.matmul(
            member.astype(grad.dtype),
            grad.reshape(-1, grad.shape[-1]),
            preferred_element_type=jnp.result_type(grad.dtype, jnp.float32),
        )
        return jax.lax.cond(  # type: ignore[no-any-return]
            jnp.all(jnp.isfinite(rows)),
            lambda: jnp.pad(rows, ((0, table.shape[0] - length), (0, 0))).astype(
                grad.dtype
            ),
            lambda: table.at[ids].add(grad),
        )


class MatrixPositions(PaddedPositions):
    r"""Use position membership matrices on both passes.

    Each token $t$ reads a single row $p_t$ from the learned position table $P$. This
    rule records that choice with one entry equal to one in row $t$ of $M$. Every other
    entry in the row is zero.

    $$
    M_{t,r}=[p_t=r],\qquad Y=MP,\qquad \nabla P=M^\top G.
    $$

    The forward product selects the vectors $Y$. The backward product sums incoming
    gradients $G$ for each position. These replace individual lookups and repeated
    writes, but the size of $M$ grows quadratically with sequence length. The rule falls
    back to ordinary operations if infinities or NaNs could spread between rows.

    References:
        [SparseTransX](https://proceedings.mlsys.org/paper_files/paper/2025/file/36e2967f87c3362e37cf988781a887ad-Paper-Conference.pdf)
        uses sparse matrix products for embedding operations. This rule
        uses a small dense membership matrix.
    """

    @staticmethod
    def _lookup(table: jax.Array, positions: jax.Array) -> jax.Array:
        """Avoid spreading a nonfinite row to unrelated positions."""
        length = positions.shape[-1]
        return jax.lax.cond(  # type: ignore[no-any-return]
            jnp.all(jnp.isfinite(table)),
            lambda: jax.nn.one_hot(positions, length, dtype=table.dtype)
            @ table[:length],
            lambda: jnp.take(table, positions, axis=0),
        )


class SequencePositions(PaddedPositions):
    r"""Give each sequence a separate buffer before summing across the batch.

    Tokens in different sequences may all write their gradients to one position row. This
    rule gives each sequence $b$ its own temporary table $S$. At column $t$, position
    $p_{b,t}$ determines where the gradient $g_{b,t}$ goes.

    $$
    S_{b,r}=\sum_{t:p_{b,t}=r}g_{b,t},\qquad
    \nabla P_r=\sum_b S_{b,r}.
    $$

    The first sum lets each sequence update its own rows independently. The second sum
    combines matching rows $r$ across sequences to produce the gradient of position table
    $P$. This requires one temporary vector per sequence and position.

    References:
        ``theseus.model.models.base.GPT.positions`` computes the original
        positions from a padding mask.
    """

    @staticmethod
    def _reduce(table: jax.Array, ids: jax.Array, grad: jax.Array) -> jax.Array:
        """Avoid collisions between the same position in different sequences."""
        batch, length = ids.shape
        buffers = jnp.zeros(grad.shape, jnp.result_type(grad.dtype, jnp.float32))
        buffers = buffers.at[jnp.arange(batch)[:, None], ids].add(
            grad.astype(buffers.dtype)
        )
        return jnp.pad(buffers.sum(0), ((0, table.shape[0] - length), (0, 0))).astype(
            grad.dtype
        )


class ShiftedPositions(PaddedPositions):
    r"""Align left-padded sequences by their first token before adding gradients.

    With $k_b$ leading padding tokens in sequence $b$, the first real token sits at
    column $k_b$ and uses position zero. Later tokens use consecutive positions. Here
    $g_{b,t}$ is the gradient at column $t$, with zero beyond the sequence.

    $$
    \nabla P_r=\begin{cases}
    \sum_b\sum_{t=0}^{k_b}g_{b,t} & r=0,\\
    \sum_b g_{b,k_b+r} & r>0.
    \end{cases}
    $$

    The backward pass lines up gradients for the same position $r$ across sequences and
    sums each column. This avoids repeated writes to position table $P$. Row zero
    includes the first real token and all leading padding. If padding follows any real
    token, the rule uses the original indexed addition.

    References:
        ``theseus.model.models.base.GPT.positions`` computes the original
        positions from a padding mask.
    """

    @staticmethod
    def _reduce(table: jax.Array, ids: jax.Array, grad: jax.Array) -> jax.Array:
        """Use the original scatter if padding appears after a token."""
        mask = ids
        length = mask.shape[1]

        def shifted() -> jax.Array:
            """Count all padding and the first real token toward position zero."""
            offsets = length - mask.sum(axis=-1, keepdims=True)
            columns = jnp.arange(length)
            rows = jnp.take_along_axis(
                grad, (offsets + columns)[..., None], axis=1, mode="fill", fill_value=0
            )
            dtype = jnp.result_type(grad.dtype, jnp.float32)
            first = jnp.where((columns <= offsets)[..., None], grad, 0).sum(
                axis=(0, 1), dtype=dtype
            )
            total = jnp.concatenate((first[None, :], rows[:, 1:].sum(0, dtype=dtype)))
            return jnp.pad(total, ((0, table.shape[0] - length), (0, 0))).astype(
                grad.dtype
            )

        return jax.lax.cond(  # type: ignore[no-any-return]
            jnp.any(mask[:, :-1] & ~mask[:, 1:]),
            lambda: table.at[LearnedPositions._positions(mask)].add(grad),
            shifted,
        )
