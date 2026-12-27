"""Batch independent gradients outside the reverse delta scan.

Only the incoming state gradient must reach the preceding chunk.
Once the scan has saved the gradient of each outgoing state and error,
all key, value and retention gradients can be formed together. These
rules use custom VJPs and cannot be used with forward-mode AD.
"""

from functools import partial
from typing import Any
import jax
from theseus.registry import flextape
from jax import Array
import jax.numpy as jnp
from .qwen_scan import ChunkScan


class BatchBackward(ChunkScan):
    r"""Defer independent products until all state gradients are available.

    Each chunk uses keys $K$ to write the prediction error $Z$ into the state. The
    backward pass visits chunks in reverse order to find how the loss $L$ changes with
    each state. Call the gradient for the updated state $G$.

    $$
    \Delta S=K^\top Z,\qquad \nabla_K L=ZG^\top.
    $$

    Earlier chunks need the state gradient, but they never use the key gradient. This
    FlexTape keeps the original forward pass and saves each $G$ during the backward pass.
    It then computes the key gradients for all chunks together. This costs extra memory
    and rules out forward-mode differentiation.

    References:
        [Gated Delta Networks](https://arxiv.org/abs/2412.06464) describes the recurrence
        implemented by ``GatedDeltaCore._advance_chunk``.
    """

    @staticmethod
    def _step(previous: Array, blocks: tuple[Array, ...]) -> Any:
        """Read the current chunk before advancing to the next one."""
        q, k, v, keys, r, w = blocks
        state, (_, z) = ChunkScan._advance(previous, (k, v, keys, r))
        return state, (q @ previous + w @ z, previous, z)

    @staticmethod
    def _forward(initial: Array, blocks: tuple[Array, ...], unroll: int) -> Any:
        """Keep the original readout order and save the state and prediction error."""
        final, (out, previous, z) = jax.lax.scan(
            BatchBackward._step, initial, blocks, unroll=unroll
        )
        q, k, _, keys, r, w = blocks
        return (final, out), (q, w, k, keys, r, previous, z)

    @staticmethod
    @partial(jax.custom_vjp, nondiff_argnums=(2,))
    def _scan(initial: Array, blocks: tuple[Array, ...], unroll: int) -> Any:
        """Return just the source outputs outside differentiation."""
        return BatchBackward._forward(initial, blocks, unroll)[0]

    @staticmethod
    def _backward(unroll: int, saved: Any, outputs: Any) -> Any:
        """Apply both independent readout derivatives before the reverse scan."""
        q, w, k, keys, r, previous, z = saved
        dfinal, dy = outputs
        initial, parts = ReadoutBackward._gradients(
            unroll, (k, keys, r, previous, z), (dfinal, (q.mT @ dy, w.mT @ dy))
        )
        return initial, (dy @ previous.mT, *parts, dy @ z.mT)

    NICE = 30

    @classmethod
    def run(cls, state: Array, *blocks: Array) -> Any:
        """Use the original forward scan with a batched reverse pass.

        Args:
            state: Initial matrices.
            *blocks: The six inputs to each chunk.

        Returns:
            Final matrices and all chunk outputs.
        """
        return BatchBackward._scan(state, blocks, cls.unroll)


class UnrolledBackward(BatchBackward):
    r"""Batch reverse products after Unroll.

    After ``Unroll``, each loop iteration handles four consecutive chunks. Chunk $i$
    writes its error $Z_i$ using keys $K_i$. The gradient $G_i$ measures how the loss $L$
    changes with the state after that write.

    $$
    \Delta S_i=K_i^\top Z_i,\qquad
    \nabla_{K_i}L=Z_iG_i^\top.
    $$

    The backward pass must follow the four state updates in reverse order. Computing the
    key gradient at each step adds work that earlier chunks never use. This FlexTape
    stores each $G_i$ so it can compute all the key gradients in one batch after the loop.

    References:
        [Gated Delta Networks](https://arxiv.org/abs/2412.06464) describes the recurrence
        implemented by ``GatedDeltaCore._advance_chunk``.
    """

    unroll = 4


class ReadoutBackward(ChunkScan):
    r"""Batch gradients of the shorter state scan emitted by Readout.

    After ``Readout``, the prediction error $Z$ affects the loss $L$ twice. The chunk
    output contributes a gradient $H$. The state update contributes another through the
    keys $K$ and the gradient $G$ of the updated state.

    $$
    \Delta S=K^\top Z,\qquad \nabla_Z L=H+KG,\qquad
    \nabla_K L=ZG^\top.
    $$

    The backward pass needs both contributions to carry the gradient into the preceding
    chunk. The gradient for $K$ can wait. This FlexTape stores $G$ at each step so it can
    compute the key gradients together after the loop.

    References:
        [Gated Delta Networks](https://arxiv.org/abs/2412.06464) describes the recurrence
        implemented by ``GatedDeltaCore._advance_chunk``.
    """

    @staticmethod
    def _reverse(grad: Array, block: tuple[Array, ...]) -> Any:
        """Propagate the state gradient while saving each local error gradient."""
        k, keys, r, dstate, dz = block
        dz = dz + k @ grad
        return dstate + r * grad - keys.mT @ dz, (grad, dz)

    @staticmethod
    def _gradients(unroll: int, saved: Any, outputs: Any) -> Any:
        """Compute all writes, keys and retention derivatives in three batches."""
        k, keys, r, previous, z = saved
        dfinal, (dstate, dz) = outputs
        initial, (g, dz) = jax.lax.scan(
            ReadoutBackward._reverse,
            dfinal,
            (k, keys, r, dstate, dz),
            reverse=True,
            unroll=unroll,
        )
        return initial, (
            z @ g.mT,
            dz,
            -dz @ previous.mT,
            jnp.sum(previous * g, axis=(-2, -1), keepdims=True),
        )

    @staticmethod
    @partial(jax.custom_vjp, nondiff_argnums=(2,))
    def _carry(initial: Array, blocks: tuple[Array, ...], unroll: int) -> Any:
        """Return incoming states and errors for a deferred readout."""
        return jax.lax.scan(ChunkScan._advance, initial, blocks, unroll=unroll)

    @staticmethod
    def _save_carry(initial: Array, blocks: tuple[Array, ...], unroll: int) -> Any:
        """Reuse the states and errors already returned by the scan."""
        k, _, keys, r = blocks
        result = ReadoutBackward._carry(initial, blocks, unroll)
        return result, (k, keys, r, *result[1])

    NICE = 30
    operands = 5

    @classmethod
    def match(cls, state: Array, *blocks: Array) -> tuple[Array, Any]:
        """Recognize a scan that defers all readout products.

        Args:
            state: Initial matrices.
            *blocks: Surviving keys, values, solved keys and retention.

        Returns:
            Final matrices, incoming states and prediction errors.
        """
        return jax.lax.scan(ChunkScan._advance, state, blocks, unroll=cls.unroll)

    @classmethod
    def run(cls, state: Array, *blocks: Array) -> Any:
        """Keep the deferred readout and batch the state gradients.

        Args:
            state: Initial matrices.
            *blocks: Surviving keys, values, solved keys and retention.

        Returns:
            Final matrices, incoming states and prediction errors.
        """
        return ReadoutBackward._carry(state, blocks, cls.unroll)


@flextape("qwen_unrolled_readout_backward")
class UnrolledReadoutBackward(ReadoutBackward):
    r"""Batch the gradients after Unroll and UnrolledReadout.

    After ``UnrolledReadout``, the loop advances four chunks in order and leaves their
    outputs for later. Each chunk keeps a fraction $r$ of the incoming state $S$ and uses
    keys $K$ to write the error $Z$. Let $G$ be the gradient of the loss $L$ with respect
    to the updated state.

    $$
    S'=rS+K^\top Z,\qquad \nabla_K L=ZG^\top,\qquad
    \frac{\partial L}{\partial r}=\sum_{i,j} S_{ij}G_{ij}.
    $$

    Earlier chunks need the gradient for $S$ but never use the gradients for $K$ or $r$.
    This FlexTape saves each $G$ while retracing the four updates in reverse order. It
    then computes the gradients for $K$ and $r$ across all chunks together. This uses
    extra memory and precludes forward-mode differentiation.

    References:
        [Gated Delta Networks](https://arxiv.org/abs/2412.06464) describes the recurrence
        implemented by ``GatedDeltaCore._advance_chunk``.
    """

    unroll = 4


ReadoutBackward._carry.defvjp(ReadoutBackward._save_carry, ReadoutBackward._gradients)

BatchBackward._scan.defvjp(BatchBackward._forward, BatchBackward._backward)
