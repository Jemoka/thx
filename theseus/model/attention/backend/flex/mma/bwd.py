"""Compute the matrix products in the backward pass of attention.

Choose mma = bwd.Hopper or mma = bwd.Blackwell inside a Mosaic GPU kernel.
Each works on square tiles of mma.ROWS queries by mma.ROWS keys.
D is the number of features per head.
Y is the forward output and dY is the gradient arriving from the next layer.

For one head, ignoring tile boundaries, the forward pass computes

    S = Q @ K.T / sqrt(D)
    P = softmax(S)             over the visible keys in each query row
    Y = P @ V

The two backward kernels need the same probabilities and derivatives

    dP       = dY @ V.T
    delta[i] = sum(Y[i] * dY[i])
    dS[i,j]  = P[i,j] * (dP[i,j] - delta[i])

accumulate_gradients calls normalize on the raw QK tile. To recover P
from the saved log2 normalizer L, a caller can use

    def normalize(scores):
        return probabilities(scores * scale, L, visible)

where scale = log2(e) / sqrt(D). For a visible pair this computes

    L[i]   = log2(sum(exp(S[i,j]) for j visible to query i))   saved by forward
    P[i,j] = exp2((Q[i] @ K[j]) * scale - L[i])

Hidden pairs get zero. Pass visible=None for a fully visible tile.
Supply delta to accumulate_gradients. It computes dS and adds each
product below. The dQ kernel holds queries fixed and streams keys.
The dK/dV kernel holds keys fixed and streams queries.

    kernel    fixed     streamed    computes    add to each accumulator
    ------    --------  --------    ----------  -----------------------
    dQ        Q, dY     K, V        P, dP       dS   @ K
    dK, dV    K, V      Q, dY       P.T, dP.T   dS.T @ Q  and  P.T @ dY

For example, compute dQ inside a kernel with the following steps.
Reserve mma.scratch(D, dtype, 1) in the launcher's scratch_types.
Q, dY, K and V below are two-dimensional shared-memory references.
Broadcast L and delta along the key axis before this loop.

    state = mma.zero(D, scratch)
    for K, V, visible in key_tiles:
        state = mma.accumulate_gradients(
            state, (Q, dY), (K, V), normalize, delta, scratch
        )
    dq = mma.finish(state, 0, scratch) * D**-0.5

For dK and dV reserve two outputs. Each column now represents one query.
Broadcast L and delta down the columns. Include every query head sharing
these keys and values in the same sum.

    state = mma.zero(D, scratch)
    for Q, dY, visible, L, delta in query_tiles:
        state = mma.accumulate_gradients(
            state, (K, V), (Q, dY), normalize, delta, scratch
        )
    dk = mma.finish(state, 0, scratch) * D**-0.5
    dv = mma.finish(state, 1, scratch)

Only dQ and dK need the factor 1 / sqrt(D) from S. Both loops sum in FP32,
including when there are no tiles to visit and the result stays zero.

For a score modifier, use score_products to get P and dP separately.
Apply the modifier's derivative to dS before calling accumulate.
"""

from typing import Any, Callable, ClassVar, Protocol, TypeVar, cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as gpu

T = TypeVar("T")


class MMA(Protocol):
    """Accumulate one output for dQ or two outputs for dK and dV."""

    ROWS: ClassVar[int]
    LAYOUT: ClassVar[gpu.Layout]

    @classmethod
    def scratch(cls, width: int, dtype: Any, count: int) -> tuple[Any, ...]:
        """Reserve storage for the tile products and count FP32 outputs.

        Args:
            width: Features per head.
            dtype: Element type of the input heads.
            count: One output for dQ, two for dK and dV.

        Returns:
            Storage specifications for the requested gradient tiles.
        """
        ...

    @classmethod
    def zero(cls, width: int, scratch: Any) -> tuple[Any, ...]:
        """Start the sum for each output at zero.

        Args:
            width: Features per head.
            scratch: Storage from scratch().

        Returns:
            Initial state for accumulate().
        """
        ...

    @classmethod
    def score_products(
        cls,
        fixed: tuple[Any, Any],
        streamed: tuple[Any, Any],
        normalize: Callable[[jax.Array], T],
        scratch: Any,
    ) -> tuple[T, jax.Array]:
        """Return normalize(Q @ K.T) and dP with the fixed tokens on rows.

        Args:
            fixed: Q and dY for dQ, or K and V for dK and dV.
            streamed: K and V for dQ, or Q and dY for dK and dV.
            normalize: Converts raw dot products into masked probabilities.
            scratch: Storage from scratch().

        Returns:
            Probabilities and their gradients, with fixed tokens on rows.
        """
        ...

    @staticmethod
    def accumulate(
        state: tuple[Any, ...],
        products: tuple[tuple[jax.Array, Any], ...],
        scratch: Any,
    ) -> tuple[Any, ...]:
        """Add left @ right to each output in order. Keep the returned loop state.

        Args:
            state: Output of zero() or the previous accumulate().
            products: One pair of matrix operands per output, in order.
            scratch: Storage from scratch().

        Returns:
            Updated state for the next tile or finish().
        """
        ...

    @classmethod
    def accumulate_gradients(
        cls,
        state: tuple[Any, ...],
        fixed: tuple[Any, Any],
        streamed: tuple[Any, Any],
        normalize: Callable[[jax.Array], jax.Array],
        correction: jax.Array,
        scratch: Any,
    ) -> tuple[Any, ...]:
        """Add one tile to dQ or to dK and dV for unmodified scores.

        Args:
            state: One accumulator for dQ, two for dK and dV.
            fixed: Q and dY for dQ, or K and V for dK and dV.
            streamed: K and V for dQ, or Q and dY for dK and dV.
            normalize: Recover P from the raw query-key products.
            correction: Y · dY for each query, broadcast over keys.
            scratch: Storage from scratch().

        Returns:
            Updated accumulators for the next tile or finish().
        """
        p, dp = cls.score_products(fixed, streamed, normalize, scratch)
        ds = p * (dp - correction)
        dtype = streamed[0].dtype
        products: tuple[tuple[jax.Array, Any], ...] = ((ds.astype(dtype), streamed[0]),)
        if len(state) == 2:
            products += ((p.astype(dtype), streamed[1]),)
        return cls.accumulate(state, products, scratch)

    @classmethod
    def finish(cls, state: tuple[Any, ...], index: int, scratch: Any) -> jax.Array:
        """Read one FP32 sum by zero-based output index before applying the score scale.

        Args:
            state: Output of the last accumulate(), or zero() if empty.
            index: Zero for dQ or dK, one for dV.
            scratch: Storage from scratch().

        Returns:
            One FP32 gradient tile before scaling dQ or dK.
        """
        ...


class Hopper(MMA):
    """Keep each FP32 gradient in registers over the entire tile loop."""

    ROWS = 64
    LAYOUT = gpu.Layout.WGMMA

    @classmethod
    def scratch(cls, width: int, dtype: Any, count: int) -> tuple[Any, ...]:
        """Count the register accumulators without allocating shared memory.

        Args:
            width: Features per head.
            dtype: Element type of the input heads.
            count: One output for dQ, two for dK and dV.

        Returns:
            Storage specifications for the requested gradient tiles.
        """
        return (None,) * count

    @classmethod
    def zero(cls, width: int, scratch: Any) -> tuple[jax.Array, ...]:
        """Clear one register tile per output.

        Args:
            width: Features per head.
            scratch: Storage from scratch().

        Returns:
            Initial state for accumulate().
        """
        return tuple(
            gpu.layout_cast(jnp.zeros((cls.ROWS, width), jnp.float32), cls.LAYOUT)
            for _ in scratch
        )

    @classmethod
    def score_products(
        cls,
        fixed: tuple[Any, Any],
        streamed: tuple[Any, Any],
        normalize: Callable[[jax.Array], T],
        scratch: Any,
    ) -> tuple[T, jax.Array]:
        """Recover P while the WGMMA for dP is in flight.

        Args:
            fixed: Q and dY for dQ, or K and V for dK and dV.
            streamed: K and V for dQ, or Q and dY for dK and dV.
            normalize: Converts raw dot products into masked probabilities.
            scratch: Storage from scratch().

        Returns:
            Probabilities and their gradients, with fixed tokens on rows.
        """

        def issue(scores: Any, gradients: Any) -> tuple[T, jax.Array]:
            gpu.wgmma(scores, fixed[0], gpu.transpose_ref(streamed[0], (1, 0)))
            gpu.wgmma(gradients, fixed[1], gpu.transpose_ref(streamed[1], (1, 0)))
            scores = gpu.wgmma_accumulator_load(scores, wait_n=1)
            return normalize(scores), gradients[...]

        tile = gpu.ACC((cls.ROWS, cls.ROWS), jnp.float32)  # type: ignore[attr-defined]
        return cast(tuple[T, jax.Array], pl.run_scoped(issue, tile, tile))

    @staticmethod
    def accumulate(
        state: tuple[Any, ...],
        products: tuple[tuple[jax.Array, Any], ...],
        scratch: Any,
    ) -> tuple[jax.Array, ...]:
        """Submit all output products before reading either accumulator.

        Args:
            state: Output of zero() or the previous accumulate().
            products: One pair of matrix operands per output, in order.
            scratch: Storage from scratch().

        Returns:
            Updated state for the next tile or finish().
        """

        def issue(accumulators: Any) -> None:
            for acc, (left, right) in zip(accumulators, products, strict=True):
                gpu.wgmma(acc, left, right)

        initial = tuple(gpu.ACC.init(acc) for acc in state)  # type: ignore[attr-defined,no-untyped-call]
        return pl.run_state(issue)(initial)

    @classmethod
    def finish(cls, state: tuple[Any, ...], index: int, scratch: Any) -> jax.Array:
        """Return the completed register tile.

        Args:
            state: Output of the last accumulate(), or zero() if empty.
            index: Zero for dQ or dK, one for dV.
            scratch: Storage from scratch().

        Returns:
            One FP32 gradient tile before scaling dQ or dK.
        """
        return cast(jax.Array, state[index])


class Blackwell(MMA):
    """Keep each FP32 gradient in its own tensor memory buffer until the final store."""

    ROWS = 128
    LAYOUT = gpu.Layout.TCGEN05

    @classmethod
    def scratch(cls, width: int, dtype: Any, count: int) -> tuple[Any, ...]:
        """Share one score tile and packed operand across the output products.

        Args:
            width: Features per head.
            dtype: Element type of the input heads.
            count: One output for dQ, two for dK and dV.

        Returns:
            Storage specifications for the requested gradient tiles.
        """
        square = (cls.ROWS, cls.ROWS)
        return (
            gpu.TMEM(square, jnp.float32),
            gpu.Barrier(orders_tensor_core=True),
            gpu.TMEM(square, dtype, packed=True),
            tuple(gpu.TMEM((cls.ROWS, width), jnp.float32) for _ in range(count)),
        )

    @classmethod
    def zero(cls, width: int, scratch: Any) -> tuple[None, ...]:
        """Clear each tensor memory destination before the first product.

        Args:
            width: Features per head.
            scratch: Storage from scratch().

        Returns:
            Initial state for accumulate().
        """
        *_, destinations = scratch
        for dst in destinations:
            zeros = gpu.layout_cast(
                jnp.zeros((cls.ROWS, width), jnp.float32), cls.LAYOUT
            )
            gpu.async_store_tmem(dst, zeros)
            gpu.commit_tmem()  # type: ignore[no-untyped-call]
        return (None,) * len(destinations)

    @classmethod
    def score_products(
        cls,
        fixed: tuple[Any, Any],
        streamed: tuple[Any, Any],
        normalize: Callable[[jax.Array], T],
        scratch: Any,
    ) -> tuple[T, jax.Array]:
        """Read P before reusing its tensor memory for dP.

        Args:
            fixed: Q and dY for dQ, or K and V for dK and dV.
            streamed: K and V for dQ, or Q and dY for dK and dV.
            normalize: Converts raw dot products into masked probabilities.
            scratch: Storage from scratch().

        Returns:
            Probabilities and their gradients, with fixed tokens on rows.
        """
        scores = cls._multiply_transposed(fixed[0], streamed[0], scratch)
        return normalize(scores), cls._multiply_transposed(
            fixed[1], streamed[1], scratch
        )

    @staticmethod
    def accumulate(
        state: tuple[Any, ...],
        products: tuple[tuple[jax.Array, Any], ...],
        scratch: Any,
    ) -> tuple[Any, ...]:
        """Add each product to its own destination using the same packed left operand buffer.

        Args:
            state: Output of zero() or the previous accumulate().
            products: One pair of matrix operands per output, in order.
            scratch: Storage from scratch().

        Returns:
            Updated state for the next tile or finish().
        """
        _, ready, weights, destinations = scratch
        for dst, (left, right) in zip(destinations, products, strict=True):
            gpu.async_store_tmem(weights, left)
            gpu.commit_tmem()  # type: ignore[no-untyped-call]
            gpu.tcgen05_mma(dst, weights, right, ready, accumulate=True)
            gpu.barrier_wait(ready)
        return state

    @classmethod
    def accumulate_gradients(
        cls,
        state: tuple[Any, ...],
        fixed: tuple[Any, Any],
        streamed: tuple[Any, Any],
        normalize: Callable[[jax.Array], jax.Array],
        correction: jax.Array,
        scratch: Any,
    ) -> tuple[Any, ...]:
        """Stream dP in strips so only P needs a full register tile.

        Args:
            state: One accumulator for dQ, two for dK and dV.
            fixed: Q and dY for dQ, or K and V for dK and dV.
            streamed: K and V for dQ, or Q and dY for dK and dV.
            normalize: Recover P from the raw query-key products.
            correction: Y · dY for each query, broadcast over keys.
            scratch: Storage from scratch().

        Returns:
            Updated accumulators for the next tile or finish().
        """
        tile, ready, packed, outputs = scratch
        scores = cls._multiply_transposed(fixed[0], streamed[0], scratch)
        # Overlap dY @ V.T with reconstruction of the probabilities.
        gpu.tcgen05_mma(
            tile,
            fixed[1],
            gpu.transpose_ref(streamed[1], (1, 0)),
            ready,
            accumulate=False,
        )
        p = normalize(scores)
        gpu.barrier_wait(ready)

        # Read 16 columns of dP at a time alongside the full P tile.
        # Round dS only after the FP32 subtraction and multiplication.
        strip = 16
        dtype = streamed[0].dtype
        for offset in range(0, cls.ROWS, strip):
            columns = slice(offset, offset + strip)
            dp = gpu.async_load_tmem(tile.at[:, columns], layout=cls.LAYOUT)
            ds = p[:, columns] * (dp - correction[:, columns])
            gpu.async_store_tmem(packed.at[:, columns], ds.astype(dtype))
        gpu.wait_load_tmem()  # type: ignore[no-untyped-call]
        gpu.commit_tmem()  # type: ignore[no-untyped-call]
        gpu.tcgen05_mma(outputs[0], packed, streamed[0], ready, accumulate=True)
        gpu.barrier_wait(ready)
        if len(outputs) == 2:
            # Once dK has read dS, reuse that buffer for P.
            gpu.async_store_tmem(packed, p.astype(dtype))
            gpu.commit_tmem()  # type: ignore[no-untyped-call]
            gpu.tcgen05_mma(outputs[1], packed, streamed[1], ready, accumulate=True)
            gpu.barrier_wait(ready)
        return state

    @classmethod
    def finish(cls, state: tuple[Any, ...], index: int, scratch: Any) -> jax.Array:
        """Read the selected output from tensor memory.

        Args:
            state: Output of the last accumulate(), or zero() if empty.
            index: Zero for dQ or dK, one for dV.
            scratch: Storage from scratch().

        Returns:
            One FP32 gradient tile before scaling dQ or dK.
        """
        *_, destinations = scratch
        return cls._read_tmem(destinations[index])

    @classmethod
    def _multiply_transposed(cls, a: Any, b: Any, scratch: Any) -> jax.Array:
        scores, ready, *_ = scratch
        gpu.tcgen05_mma(
            scores, a, gpu.transpose_ref(b, (1, 0)), ready, accumulate=False
        )
        gpu.barrier_wait(ready)
        return cls._read_tmem(scores)

    @classmethod
    def _read_tmem(cls, buffer: Any) -> jax.Array:
        result = gpu.async_load_tmem(buffer, layout=cls.LAYOUT)
        gpu.wait_load_tmem()  # type: ignore[no-untyped-call]
        return result
