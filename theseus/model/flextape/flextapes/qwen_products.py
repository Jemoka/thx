"""Rearrange the products of a gated delta update.

These alternatives preserve the real-valued formulas. Reordered products
and sums can round differently in floating-point arithmetic.
"""

from typing import Any, ClassVar
import jax
import jax.numpy as jnp
from jax import Array
from .qwen_scan import ChunkScan


class PackWrites(ChunkScan):
    r"""Multiply the error by both the write keys and the local weights at once.

    Each chunk multiplies its prediction error $Z$ twice. The keys $K$ determine the
    correction to the state, and the local weights $W$ determine the correction to the
    output.

    $$
    \begin{bmatrix}K^\top\\ W\end{bmatrix} Z
    =\begin{bmatrix}K^\top Z\\ WZ\end{bmatrix}.
    $$

    This FlexTape stacks the rows of $K^\top$ and $W$ before the loop. One matrix product
    per chunk then gives both corrections. The top rows update the state and the bottom
    rows contribute to the output. Building the larger matrix may require a copy.

    References:
        [Gated Delta Networks](https://arxiv.org/abs/2412.06464) describes the recurrence
        implemented by ``GatedDeltaCore._advance_chunk``.
    """

    NICE = 20
    pack_reads: ClassVar[bool] = False

    @classmethod
    def run(cls, state: Array, *blocks: Array) -> tuple[Array, Any]:
        """Join the rows that multiply the same matrix.

        Args:
            state: Initial matrices.
            *blocks: The six inputs to each chunk.

        Returns:
            Updated matrices and all chunk outputs.
        """
        q, k, v, keys, r, w = blocks
        writes = jnp.concatenate((k.mT, w), axis=-2)
        reads = jnp.concatenate((keys, q), axis=-2) if cls.pack_reads else q

        def step(s: Array, block: tuple[Array, ...]) -> tuple[Array, Array]:
            """Split the result back into a state update and an output."""
            if cls.pack_reads:
                read, write, value, decay = block
                prediction, direct = jnp.split(read @ s, 2, axis=-2)
            else:
                read, write, value, solved, decay = block
                prediction, direct = solved @ s, read @ s
            update, local = jnp.split(
                write @ (value - prediction), (s.shape[-2],), axis=-2
            )
            return s * decay + update, direct + local

        inputs = (
            (reads, writes, v, r) if cls.pack_reads else (reads, writes, v, keys, r)
        )
        return jax.lax.scan(step, state, inputs, unroll=cls.unroll)


class PackReadsAndWrites(PackWrites):
    r"""Also multiply the query and key rows by the incoming state together.

    A chunk usually performs four matrix products. The keys $P$ predict values from the
    incoming state $S$, and the queries $Q$ read that same state. The write keys $K$ and
    local weights $W$ then use the same prediction error $Z$ to correct the state and
    output.

    $$
    \begin{bmatrix}P\\Q\end{bmatrix}S
    =\begin{bmatrix}PS\\QS\end{bmatrix},\qquad
    \begin{bmatrix}K^\top\\W\end{bmatrix}Z
    =\begin{bmatrix}K^\top Z\\WZ\end{bmatrix}.
    $$

    This FlexTape stacks the rows that multiply $S$ and the rows that multiply $Z$ before
    the loop starts. Each chunk now computes two larger products. Building the two stacks
    may require copies, and the larger products can round differently.

    References:
        [Gated Delta Networks](https://arxiv.org/abs/2412.06464) describes the recurrence
        implemented by ``GatedDeltaCore._advance_chunk``.
    """

    pack_reads = True


class UnrolledPacked(PackReadsAndWrites):
    r"""Apply both row combinations after unrolling the scan.

    After ``Unroll``, each iteration handles four chunks in order. Within chunk $i$, the
    keys $P_i$ predict the values $V_i$ from the incoming state $S_i$. The queries $Q_i$
    read the same state, so one product can supply both the prediction and the query
    result.

    $$
    \begin{bmatrix}V_i-Z_i\\Q_iS_i\end{bmatrix}
    =\begin{bmatrix}P_i\\Q_i\end{bmatrix}S_i,\qquad
    \begin{bmatrix}K_i^\top Z_i\\W_iZ_i\end{bmatrix}
    =\begin{bmatrix}K_i^\top\\W_i\end{bmatrix}Z_i.
    $$

    Subtracting the prediction from $V_i$ gives the error $Z_i$. A second product uses the
    write keys $K_i$ and local weights $W_i$ to correct the state and output together.
    This FlexTape halves the number of products per chunk, but stacking the rows takes
    extra space.

    References:
        [Gated Delta Networks](https://arxiv.org/abs/2412.06464) describes the recurrence
        implemented by ``GatedDeltaCore._advance_chunk``.
    """

    unroll = 4


class AffineUpdate(ChunkScan):
    r"""Compute each chunk's linear map and additive update before scanning.

    A chunk uses keys $P$ to predict the values $V$ from the incoming state $S$. It keeps
    a fraction $r$ of $S$ and writes the prediction error using keys $K$. Normally both
    products wait for the preceding chunk. Here $I$ is the identity matrix.

    $$
    S'=rS+K^\top(V-PS)
    =(rI-K^\top P)S+K^\top V.
    $$

    This FlexTape computes $rI-K^\top P$ and $K^\top V$ for all chunks before the loop.
    Once $S$ arrives, a single matrix product and an addition give the next state. The
    shorter loop costs extra arithmetic and storage for a matrix per chunk.

    References:
        [Gated Delta Networks](https://arxiv.org/abs/2412.06464) describes the original update.
        The affine form here still advances chunks in sequence.
    """

    @staticmethod
    def run(state: Array, *blocks: Array) -> tuple[Array, Array]:
        """Rewrite r S + Kᵀ(V − P S) as (r I − KᵀP) S + KᵀV.

        Args:
            state: Initial matrices.
            *blocks: The six inputs to each chunk.

        Returns:
            Updated matrices and all chunk outputs.
        """
        q, k, v, keys, r, w = blocks

        def step(s: Array, pair: tuple[Array, Array]) -> tuple[Array, Array]:
            """Save the incoming matrix before applying the affine update."""
            a, b = pair
            return a @ s + b, s

        matrix = r * jnp.eye(state.shape[-2], dtype=state.dtype) - k.mT @ keys
        final, previous = jax.lax.scan(step, state, (matrix, k.mT @ v))
        return final, q @ previous + w @ (v - keys @ previous)


class FoldQueries(ChunkScan):
    r"""Move local contributions to the query and value operands.

    To compute the output $Y$, queries $Q$ read the incoming state $S$. Local weights $W$
    mix the errors left after keys $P$ predict values $V$ from that state. Both terms
    usually depend on $S$.

    $$
    Y=QS+W(V-PS)=(Q-WP)S+WV.
    $$

    This FlexTape groups the terms that multiply $S$. The compiler can then compute the
    adjusted queries $Q-WP$ and the contribution $WV$ before the state arrives. This adds
    a matrix product and may change rounding.

    References:
        [Gated Delta Networks](https://arxiv.org/abs/2412.06464) describes the recurrence
        implemented by ``GatedDeltaCore._advance_chunk``.
    """

    concatenate: ClassVar[bool] = False

    @classmethod
    def run(cls, state: Array, *blocks: Array) -> tuple[Array, Array]:
        """Batch the readouts and rearrange their shared state product.

        Args:
            state: Initial matrices.
            *blocks: The six inputs to each chunk.

        Returns:
            Updated matrices and all chunk outputs.
        """
        q, k, v, keys, r, w = blocks
        final, (previous, z) = jax.lax.scan(ChunkScan._advance, state, (k, v, keys, r))
        if cls.concatenate:
            out = jnp.concatenate((q, w), axis=-1) @ jnp.concatenate(
                (previous, z), axis=-2
            )
        else:
            out = (q - w @ keys) @ previous + w @ v
        return final, out


class WideReadout(FoldQueries):
    r"""Multiply [Q, W] by the stacked incoming matrix and prediction error.

    Each chunk output $Y$ normally needs two products and a sum. Queries $Q$ read the
    incoming state $S$, and local weights $W$ mix the prediction errors $Z$.

    $$
    Y=QS+WZ=\begin{bmatrix}Q&W\end{bmatrix}
    \begin{bmatrix}S\\ Z\end{bmatrix}.
    $$

    After the state updates finish, this FlexTape places $Q$ beside $W$ and stacks $S$
    above $Z$. A single wider matrix product computes both terms and adds them for every
    chunk. Joining the arrays may require copies, and the new addition order can change
    rounding.

    References:
        [Gated Delta Networks](https://arxiv.org/abs/2412.06464) describes the recurrence
        implemented by ``GatedDeltaCore._advance_chunk``.
    """

    concatenate = True
