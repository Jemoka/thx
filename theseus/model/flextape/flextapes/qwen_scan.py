"""Schedule the recurrent updates in a gated delta network.

A chunk reads an incoming matrix S. Its predicted values are keys @ S.
The error Z is the difference between observed and predicted values.
A chunk writes Kᵀ Z to the decayed state and returns Q S + W Z.
Only the new state must be ready before the next chunk.
"""

from typing import Any, ClassVar
import jax
from theseus.registry import flextape
from jax import Array
import jax.numpy as jnp

from theseus.model.attention.core.delta import GatedDeltaCore
from theseus.model.flextape import FlexTape


class ChunkScan(FlexTape):
    r"""Require the complete scan body, including its two outputs.

    Each chunk reads a matrix $S$ that summarizes earlier tokens. The keys $P$ use it to
    predict the values $V$. The error $Z$ tells us what the prediction missed.

    $$
    Z=V-PS,\qquad S'=rS+K^\top Z,\qquad Y=QS+WZ.
    $$

    The next chunk inherits a fraction $r$ of $S$ plus the correction written by keys $K$.
    The current output $Y$ combines what the queries $Q$ read from $S$ with the errors
    weighted by $W$. This base class checks the entire loop so a replacement must account
    for both $S'$ and $Y$.

    References:
        [Gated Delta Networks](https://arxiv.org/abs/2412.06464) describes the recurrence
        implemented by ``GatedDeltaCore._advance_chunk``.
    """

    @staticmethod
    def _advance(
        state: Array, block: tuple[Array, ...]
    ) -> tuple[Array, tuple[Array, Array]]:
        """Save incoming states and errors for the independent readouts."""
        k, v, keys, retention = block
        z = v - keys @ state
        return state * retention + k.mT @ z, (state, z)

    unroll: ClassVar[int] = 1
    operands: ClassVar[int] = 7

    @classmethod
    def match_inputs(cls, producers: Any) -> Any:
        """Find possible chunk updates by inspecting the inputs of each scan.

        Args:
            producers: Operations defining each value in the program.

        Yields:
            Types of the state and the arrays indexed by time.
        """
        for eq in producers.values():
            if eq.primitive is not jax.lax.scan_p or len(eq.invars) != cls.operands:
                continue
            if (
                eq.params["unroll"] != cls.unroll
                or eq.params["num_consts"]
                or eq.params["num_carry"] != 1
            ):
                continue
            args = tuple(v.aval for v in eq.invars)
            state, k, v, keys, r = args if cls.operands == 5 else (args[0], *args[2:6])
            # The explicit adjoint sums only the two matrix axes. A retention
            # scalar belongs to each matrix, and batch axes cannot broadcast.
            if not all(
                isinstance(x, jax.core.ShapedArray) and x.dtype == state.dtype
                for x in args
            ):
                continue
            if (
                state.ndim < 2
                or not jnp.issubdtype(state.dtype, jnp.floating)
                or k.ndim != state.ndim + 1
            ):
                continue
            batch = (k.shape[0], *state.shape[:-2])
            m = k.shape[-2]
            if (
                k.shape != (*batch, m, state.shape[-2])
                or keys.shape != k.shape
                or v.shape != (*batch, m, state.shape[-1])
                or r.shape != (*batch, 1, 1)
            ):
                continue
            if cls.operands == 7 and (
                args[1].shape != k.shape or args[-1].shape != (*batch, m, m)
            ):
                continue
            yield args

    @classmethod
    def match(cls, state: Array, *blocks: Array) -> tuple[Array, Any]:
        """Trace the original update to check its equations before replacing it.

        Args:
            state: Initial matrix for each head.
            *blocks: Queries, surviving keys, values, solved keys, retention and
                local weights. Each array starts with the chunk index.

        Returns:
            Final matrices and all output values in chunk order.
        """
        return jax.lax.scan(
            GatedDeltaCore._advance_chunk, state, blocks, unroll=cls.unroll
        )


@flextape("qwen_unroll")
class Unroll(ChunkScan):
    r"""Expose four dependent chunks at a time to the compiler.

    Each chunk needs the state left by its predecessor. Chunk $i$ keeps a fraction $r_i$
    of the incoming state $S_i$ and uses keys $K_i$ to write the prediction error $Z_i$.

    $$
    S_{i+1}=r_i S_i+K_i^\top Z_i,\qquad i=t,t+1,t+2,t+3.
    $$

    The usual loop advances one chunk per iteration. This FlexTape puts four consecutive
    updates in each iteration, starting at chunk $t$. The updates still run in order. The
    compiler sees a larger loop body and has fewer loop boundaries to manage.

    References:
        [Gated Delta Networks](https://arxiv.org/abs/2412.06464) describes the recurrence
        implemented by ``GatedDeltaCore._advance_chunk``.
    """

    NICE = 10

    @staticmethod
    def run(state: Array, *blocks: Array) -> tuple[Array, Any]:
        """Unroll the original update without changing its order.

        Args:
            state: Initial matrices.
            *blocks: The six inputs to each chunk.

        Returns:
            Final matrices and all chunk outputs.
        """
        return jax.lax.scan(GatedDeltaCore._advance_chunk, state, blocks, unroll=4)


class Readout(ChunkScan):
    r"""Batch the readout products after finishing all state updates.

    The usual loop computes an output $Y_i$ for every chunk before moving on. Queries
    $Q_i$ read the incoming state $S_i$, and weights $W_i$ mix the prediction errors $Z_i$
    within the chunk.

    $$
    Y_i=Q_i S_i+W_i Z_i.
    $$

    The next chunk needs the updated state, but it never uses $Y_i$. This FlexTape stores
    each $S_i$ and $Z_i$ so the loop can move on immediately. After the loop, two batched
    matrix products compute the outputs for all chunks. The saved arrays take extra
    memory.

    References:
        [Gated Delta Networks](https://arxiv.org/abs/2412.06464) describes the recurrence
        implemented by ``GatedDeltaCore._advance_chunk``.
    """

    NICE = 20

    @classmethod
    def run(cls, state: Array, *blocks: Array) -> tuple[Array, Any]:
        """Run only the prediction and update in sequence.

        Args:
            state: Initial matrices.
            *blocks: The six inputs to each chunk.

        Returns:
            Final matrices and the two readout products added together.
        """
        q, k, v, keys, r, w = blocks
        final, (previous, z) = jax.lax.scan(
            ChunkScan._advance, state, (k, v, keys, r), unroll=cls.unroll
        )
        return final, q @ previous + w @ z


@flextape("qwen_unrolled_readout")
class UnrolledReadout(Readout):
    r"""Apply Readout after Unroll.

    After ``Unroll``, one loop iteration advances four chunks in order. Each chunk still
    computes its own output $Y_i$ even though later chunks only need the state update.

    $$
    (Y_i)_i=(Q_i S_i)_i+(W_i Z_i)_i.
    $$

    This FlexTape saves each incoming state $S_i$ and prediction error $Z_i$. Once the
    entire loop finishes, the queries $Q_i$ read all the states in one batch and the
    weights $W_i$ mix all the errors in another. This shortens the loop at the cost of
    storing those arrays.

    References:
        [Gated Delta Networks](https://arxiv.org/abs/2412.06464) describes the recurrence
        implemented by ``GatedDeltaCore._advance_chunk``.
    """

    unroll = 4
