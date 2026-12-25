"""Pipeline attention's two tensor-core products across successive KV tiles."""

from collections.abc import Callable
from typing import Any, ClassVar, Protocol, cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as gpu


class MMA(Protocol):
    """Compute scores and accumulate weighted values for a block of query rows.

    Each iteration covers ROWS queries and COLUMNS keys. The loop
    carries a register tile on Hopper. On Blackwell the numerator
    stays in tensor memory and the register tile is None. A pending
    value product means a previous tile has contributed to the sum.

    Call scores() to start Q @ K.T. Hopper returns scores immediately.
    Blackwell starts the product a tile ahead. Call wait_scores() to
    read it. MAX_LOG2_WEIGHT sets how far a BF16 score can climb above
    the current softmax shift before we rescale the numerator.
    """

    ROWS: ClassVar[int]
    COLUMNS: ClassVar[int] = 64
    MAX_LOG2_WEIGHT: ClassVar[float] = 0.0
    LAYOUT: ClassVar[gpu.Layout]
    wait_scores: Callable[[jax.Array, tuple[Any, ...]], jax.Array] | None = None

    @classmethod
    def scratch(cls, width: int, dtype: Any) -> tuple[Any, ...]:
        """Allocate storage that lives across all tiles of a query block.

        Args:
            width: Features per head.
            dtype: Element type of queries, keys and values.

        Returns:
            Storage specifications for one query block.
        """
        ...

    @classmethod
    def zero(cls, width: int) -> jax.Array | None:
        """Start an empty sum for a tile of queries.

        Args:
            width: Features per head.

        Returns:
            Zeroed registers, or None for tensor memory.
        """
        ...

    @classmethod
    def scores(
        cls,
        query: Any,
        keys: Any,
        scratch: tuple[Any, ...],
    ) -> jax.Array | None:
        """Start Q @ K.T and return the result if it lives in registers.

        Args:
            query: Query tile in shared memory.
            keys: Transposed key tile in shared memory.
            scratch: Storage from scratch().

        Returns:
            Raw scores, or None if wait_scores() reads them later.
        """
        ...

    @staticmethod
    def accumulate(
        prior: jax.Array | None,
        pending: jax.Array,
        scale: jax.Array,
        weights: jax.Array,
        values: Any,
        values_ready: Any,
        scratch: tuple[Any, ...],
    ) -> jax.Array | None:
        """Rescale prior rows, add weights @ V and return the next loop state.

        Args:
            prior: Running sum in registers, or None for tensor memory.
            pending: Whether a previous tile started a value product.
            scale: Multiplier for each row of the running sum.
            weights: Unnormalized softmax weights for this tile.
            values: Value tile in shared memory.
            values_ready: Barrier for the value transfer.
            scratch: Storage from scratch().

        Returns:
            Updated sum in registers, or None for tensor memory.
        """
        ...

    @staticmethod
    def finish(
        prior: jax.Array | None, pending: jax.Array, scratch: tuple[Any, ...]
    ) -> jax.Array:
        """Read the completed sum, or zero for an empty row.

        Args:
            prior: Running sum in registers, or None for tensor memory.
            pending: Whether a previous tile started a value product.
            scratch: Storage from scratch().

        Returns:
            FP32 weighted sum before dividing by the row totals.
        """
        ...


class Hopper(MMA):
    """Use register operands for probabilities and the running numerator."""

    ROWS = 64
    LAYOUT = gpu.Layout.WGMMA

    @classmethod
    def scratch(cls, width: int, dtype: Any) -> tuple[Any, ...]:
        """Keep the numerator in registers.

        Args:
            width: Features per head.
            dtype: Element type of queries, keys and values.

        Returns:
            An empty tuple. WGMMA needs no persistent scratch space.
        """
        return ()

    @classmethod
    def zero(cls, width: int) -> jax.Array | None:
        """Keep one FP32 accumulator per output element.

        Args:
            width: Features per head.

        Returns:
            An FP32 tile of zeros.
        """
        return cast(
            jax.Array,
            gpu.layout_cast(jnp.zeros((cls.ROWS, width), jnp.float32), cls.LAYOUT),
        )

    @classmethod
    def scores(
        cls,
        query: Any,
        keys: Any,
        scratch: tuple[Any, ...],
    ) -> jax.Array:
        """Compute Q @ K.T in a separate WGMMA accumulator.

        Args:
            query: Query tile in shared memory.
            keys: Transposed key tile in shared memory.
            scratch: Empty tuple from scratch().

        Returns:
            FP32 scores for the current tile.
        """

        def multiply(acc: Any) -> jax.Array:
            gpu.wgmma(acc, query, keys)
            return cast(jax.Array, acc[...])

        accumulator = gpu.ACC((query.shape[0], keys.shape[1]), jnp.float32)  # type: ignore[attr-defined]
        return cast(jax.Array, pl.run_scoped(multiply, accumulator))

    @staticmethod
    def accumulate(
        prior: jax.Array | None,
        pending: jax.Array,
        scale: jax.Array,
        weights: jax.Array,
        values: Any,
        values_ready: Any,
        scratch: tuple[Any, ...],
    ) -> jax.Array | None:
        """Rescale each row and add weights @ V using WGMMA.

        Args:
            prior: Running sum in registers.
            pending: Whether a previous tile started a value product.
            scale: Multiplier for each row of the running sum.
            weights: Unnormalized softmax weights for this tile.
            values: Value tile in shared memory.
            values_ready: Barrier for the value transfer.
            scratch: Empty tuple from scratch().

        Returns:
            The updated FP32 sum in registers.
        """
        assert prior is not None
        prior = prior * jax.lax.broadcast_in_dim(scale, prior.shape, (0,))
        gpu.barrier_wait(values_ready)
        weights = weights.astype(values.dtype)

        def multiply(acc: Any) -> None:
            gpu.wgmma(acc, weights, values)

        return cast(jax.Array, pl.run_state(multiply)(gpu.ACC.init(prior)))  # type: ignore[attr-defined,no-untyped-call]

    @staticmethod
    def finish(
        prior: jax.Array | None, pending: jax.Array, scratch: tuple[Any, ...]
    ) -> jax.Array:
        """Read the sum directly from registers.

        Args:
            prior: Running sum in registers.
            pending: Whether a previous tile started a value product.
            scratch: Empty tuple from scratch().

        Returns:
            FP32 weighted sum before dividing by the row totals.
        """
        assert prior is not None
        return prior


class Blackwell(MMA):
    """Keep scores and the numerator in independent tensor-memory allocations."""

    ROWS = 128
    # Limit unnormalized BF16 weights to 2**8 before shifting the row.
    MAX_LOG2_WEIGHT = 8.0
    LAYOUT = gpu.Layout.TCGEN05

    @classmethod
    def scratch(cls, width: int, dtype: Any) -> tuple[Any, ...]:
        """Give each in-flight product its own destination and completion barrier.

        Args:
            width: Features per head.
            dtype: Element type of queries, keys and values.

        Returns:
            Score, output and weight buffers with completion barriers.
        """
        shape = (cls.ROWS, cls.COLUMNS)
        return (
            gpu.TMEM(shape, jnp.float32),
            gpu.Barrier(orders_tensor_core=True),
            gpu.TMEM((cls.ROWS, width), jnp.float32),
            gpu.Barrier(orders_tensor_core=True),
            gpu.TMEM(shape, dtype, packed=True),
        )

    @classmethod
    def zero(cls, width: int) -> jax.Array | None:
        """Let the first value product initialize the sum in tensor memory.

        Args:
            width: Features per head.

        Returns:
            None. No register tile is needed.
        """
        return None

    @classmethod
    def scores(
        cls,
        query: Any,
        keys: Any,
        scratch: tuple[Any, ...],
    ) -> None:
        """Start Q @ K.T while normalizing the previous tile.

        Args:
            query: Query tile in shared memory.
            keys: Transposed key tile in shared memory.
            scratch: Storage from scratch().
        """
        scores, ready, *_ = scratch
        gpu.tcgen05_mma(scores, query, keys, ready, accumulate=False)

    @staticmethod
    def wait_scores(pending: jax.Array, scratch: tuple[Any, ...]) -> jax.Array:
        """Read Q @ K.T and release the previous value buffer.

        Args:
            pending: Whether a previous tile started a value product.
            scratch: Storage from scratch().

        Returns:
            FP32 scores for the current tile.
        """
        scores, ready, _, previous_ready, _ = scratch
        gpu.barrier_wait(ready)
        result = gpu.async_load_tmem(scores, layout=gpu.Layout.TCGEN05)

        @pl.when(pending)
        def release_values() -> None:
            gpu.barrier_wait(previous_ready)

        gpu.wait_load_tmem()  # type: ignore[no-untyped-call]
        return result

    @staticmethod
    def accumulate(
        prior: jax.Array | None,
        pending: jax.Array,
        scale: jax.Array,
        weights: jax.Array,
        values: Any,
        values_ready: Any,
        scratch: tuple[Any, ...],
    ) -> jax.Array | None:
        """Add weights @ V in tensor memory. Rescale only if a row shifted.

        Args:
            prior: None. The sum lives in tensor memory.
            pending: Whether a previous tile started a value product.
            scale: Multiplier for each row of the running sum.
            weights: Unnormalized softmax weights for this tile.
            values: Value tile in shared memory.
            values_ready: Barrier for the value transfer.
            scratch: Storage from scratch().

        Returns:
            None. The sum stays in tensor memory.
        """
        _, _, output, ready, probabilities = scratch
        gpu.barrier_wait(values_ready)
        gpu.async_store_tmem(probabilities, weights.astype(values.dtype))

        @pl.when(pending & (jnp.min(scale) < 1.0))
        def rescale() -> None:
            previous = gpu.async_load_tmem(output, layout=gpu.Layout.TCGEN05)
            gpu.wait_load_tmem()  # type: ignore[no-untyped-call]
            rows = jax.lax.broadcast_in_dim(scale, previous.shape, (0,))
            gpu.async_store_tmem(output, previous * rows)

        gpu.commit_tmem()  # type: ignore[no-untyped-call]
        gpu.tcgen05_mma(output, probabilities, values, ready, accumulate=pending)
        return None

    @staticmethod
    def finish(
        prior: jax.Array | None, pending: jax.Array, scratch: tuple[Any, ...]
    ) -> jax.Array:
        """Wait only if a previous tile actually issued a value product.

        Args:
            prior: None. The sum lives in tensor memory.
            pending: Whether a previous tile started a value product.
            scratch: Storage from scratch().

        Returns:
            FP32 weighted sum before dividing by the row totals.
        """
        _, _, output, ready, _ = scratch

        def read() -> jax.Array:
            gpu.barrier_wait(ready)
            result = gpu.async_load_tmem(output, layout=gpu.Layout.TCGEN05)
            gpu.wait_load_tmem()  # type: ignore[no-untyped-call]
            return result

        def empty() -> jax.Array:
            return cast(
                jax.Array,
                gpu.layout_cast(
                    jnp.zeros(output.shape, jnp.float32), gpu.Layout.TCGEN05
                ),
            )

        return cast(jax.Array, jax.lax.cond(pending, read, empty))
