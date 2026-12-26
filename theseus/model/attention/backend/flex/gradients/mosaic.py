"""Mosaic.compute launches the same kernel in two directions.

The first pass keeps Q and dY in shared memory and reads keys to form dQ.
The second keeps K and V there and reads queries to form dK and dV.
It reuses the first pass's log denominators and softmax corrections.
"""

from dataclasses import dataclass
from functools import partial
import math
from typing import TYPE_CHECKING, Any, cast

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as gpu

from theseus.model.utils.softmax import probabilities
from ....mask import Mask
from ....modifier import FetchWith
from ...base import QueryHeads
from ..base import FlexAttention, Gradients
from ..mma.bwd import MMA
from ..modification import ModifierTile
from ..tiles import TileList


if TYPE_CHECKING:
    from .base import ModifierVJP


#### public classes ####


@dataclass(frozen=True)
class Mosaic:
    """Compute attention gradients in two passes over the visible tiles.

    Attributes:
        mma: Matrix operations that use the current GPU's tensor cores.
    """

    mma: type[MMA]

    #### public methods ####

    def compute(
        self,
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        y: jax.Array,
        dy: jax.Array,
        padding_mask: jax.Array | None,
        mask: Mask,
        log_normalizer: jax.Array,
        *,
        query_heads: QueryHeads,
        modifier: "ModifierVJP | None" = None,
    ) -> Gradients:
        """Compute query gradients, then key and value gradients.

        The first pass keeps queries fixed and visits the keys they can
        read. It saves the softmax correction for each query. The second
        pass holds keys fixed and visits the queries that used them.

        Args:
            q: Query heads shaped [batch, tokens, query heads, features].
            k: Keys shaped [batch, tokens, key heads, features].
            v: Values with the same shape as k.
            y: Output from the forward pass.
            dy: Gradient of the loss with respect to y.
            padding_mask: [batch, tokens] flags. True marks real keys.
            mask: Chooses which keys each query can read.
            log_normalizer: Saved base-two log sum of exponentials per query.
            query_heads: Global head count and the first local query head.
            modifier: Optional score modifier and its gradient calculations.

        Returns:
            Gradients for q, k and v, followed by modifier gradients
            when a modifier was supplied.
        """
        mma = self.mma
        batch, length, nheads, width = q.shape
        size = mma.ROWS
        transforms = (gpu.TilingTransform((8, 64)), gpu.SwizzleTransform(128))
        block = gpu.SMEM((1, size, width), q.dtype, transforms=transforms)
        streamed = gpu.SMEM((2, size, width), q.dtype, transforms=transforms)
        vector = gpu.SMEM((2, 2, size), jnp.float32)
        pad = None if padding_mask is None else padding_mask.astype(jnp.int32)
        flags = None if pad is None else gpu.SMEM((2, size), jnp.int32)
        stats: Any = (log_normalizer, y)
        packed = jax.ShapeDtypeStruct(  # type: ignore[no-untyped-call]
            (batch, nheads, length // size, 2, size), jnp.float32
        )
        gradients = []
        modifier_gradients = []
        grid_names = FlexAttention.mosaic_grid_names()
        for transpose, outputs in ((False, (q,)), (True, (k, v))):
            tiles = TileList.new(
                mask, length, query_heads, size, size, transpose=transpose
            )
            if padding_mask is not None and modifier is None:
                tiles = tiles.padded(padding_mask, nheads, transpose=transpose)
            arrivals = (3 if transpose else 4, 2 + int(pad is not None))
            inputs = partials = sums = None
            modifier_tile = None
            if modifier is not None:
                modifier_tile = ModifierTile(modifier.modification, modifier.first_head)
                inputs = modifier_tile.buffers(size, size, transpose=transpose)
                arrivals = (
                    modifier_tile.arrivals(FetchWith.QUERY, arrivals[0]),
                    modifier_tile.arrivals(FetchWith.KEYVALUE, arrivals[1]),
                )
                # Mosaic distributes the rows across a warpgroup. Store one
                # FP32 contribution per row, then reduce across heads in JAX.
                partials = modifier.partials(
                    batch, outputs[0].shape[2], length, 1, query=not transpose
                )
                sums = jax.tree.map(lambda _: gpu.SMEM((size,), jnp.float32), partials)

            kernel = gpu.kernel(
                partial(
                    self._gradient_kernel,
                    mask=mask,
                    mma=mma,
                    transpose=transpose,
                    grid_names=grid_names,
                ),
                # Mosaic maps the last axis to CUDA x. Neighboring blocks for
                # one head reuse the same streamed tiles from L2.
                grid=(batch, outputs[0].shape[2], length // size),
                grid_names=grid_names,
                out_type=(outputs, None if transpose else packed, partials),
                scratch_types=(
                    (block, block),
                    (streamed, streamed),
                    vector,
                    flags,
                    gpu.Barrier(num_arrivals=arrivals[transpose]),
                    gpu.Barrier(num_barriers=2, num_arrivals=arrivals[not transpose]),
                    mma.scratch(width, q.dtype, len(outputs)),
                    inputs,
                    sums,
                ),
                compiler_params=gpu.CompilerParams(approx_math=True),
            )
            result, stats, extra = kernel(q, k, v, dy, stats, pad, tiles, modifier_tile)
            gradients.extend(result)
            modifier_gradients.append(extra)
        if modifier is not None and jax.tree.leaves(modifier_gradients):
            query, key = modifier_gradients
            return (
                gradients[0],
                gradients[1],
                gradients[2],
                modifier.reduce(query, key),
            )
        return gradients[0], gradients[1], gradients[2]

    #### private methods ####

    @staticmethod
    def _gradient_kernel(
        q: Any,
        k: Any,
        v: Any,
        dy: Any,
        stats: Any,
        pad: Any,
        tiles: TileList,
        modifier: ModifierTile | None,
        outputs: Any,
        packed_rows: Any,
        partials: Any,
        fixed: Any,
        stream: Any,
        statistics: Any,
        flags: Any,
        loaded: Any,
        ready: Any,
        scratch: Any,
        modifier_inputs: Any,
        modifier_sums: Any,
        *,
        mask: Mask,
        mma: type[MMA],
        transpose: bool,
        grid_names: tuple[str, str, str],
    ) -> None:
        """Accumulate a query or key-value gradient tile in Mosaic's buffers."""
        # In dQ, hold Q and dY fixed and stream K and V. In dK/dV hold K and V
        # fixed and compute K @ Q.T and V @ dY.T to avoid transposing registers.
        batch_axis, head_axis, tile_axis = grid_names
        block = lax.axis_index(tile_axis)
        batch = lax.axis_index(batch_axis)
        owner = lax.axis_index(head_axis)
        size, width = tiles.rows, q.shape[-1]
        tile = block if transpose else tiles.query_tile(block)
        row = tile * size
        group_size = q.shape[2] // k.shape[2]
        target = (batch, pl.ds(row, size), owner)
        lhs, rhs = ((k, v), (q, dy)) if transpose else ((q, dy), (k, v))

        def fetch(
            pair: Any,
            buffers: Any,
            offset: Any,
            head: Any,
            barrier: Any,
            is_query: bool,
            slot: Any,
        ) -> None:
            """Copy one pair of tiles and their row data into shared memory."""
            region = pl.ds(offset, size)
            for src, dst in zip(pair, buffers):
                gpu.copy_gmem_to_smem(
                    src.at[batch, region, head], dst.at[slot], barrier
                )
            if modifier is not None:
                side = FetchWith.QUERY if is_query else FetchWith.KEYVALUE
                if modifier.fetch_with is side:
                    modifier.fetch(modifier_inputs, batch, offset, slot, barrier)
            if is_query and transpose:
                tile_index = lax.div(jnp.int32(offset), jnp.int32(size))
                gpu.copy_gmem_to_smem(
                    stats.at[batch, head, tile_index], statistics.at[slot], barrier
                )
            elif is_query:
                normalizer, y = stats
                gpu.copy_gmem_to_smem(
                    normalizer.at[batch, head, region], statistics.at[0, 0], barrier
                )
                # Read Y once while slot 1 of the streamed V tiles is still free.
                gpu.copy_gmem_to_smem(
                    y.at[batch, region, head], stream[1].at[1], barrier
                )
            elif pad is not None:
                gpu.copy_gmem_to_smem(pad.at[batch, region], flags.at[slot], barrier)

        fetch(lhs, fixed, row, owner, loaded, not transpose, 0)
        shape = (size, size)
        i = gpu.broadcasted_iota(jnp.int32, shape, 0, layout=mma.LAYOUT) + row
        j = gpu.broadcasted_iota(jnp.int32, shape, 1, layout=mma.LAYOUT)
        recompute_center = (
            not transpose
            and modifier is not None
            and bool(jax.tree.leaves(modifier.modification))
        )
        initial = mma.zero(width, scratch)
        if modifier is not None:
            row_zeros = jax.tree.map(
                lambda _: gpu.layout_cast(
                    jnp.zeros((size,), jnp.float32), mma.LAYOUT.reduce(1)
                ),
                partials,
            )
            means = residual = None
            if recompute_center:
                means = row_zeros
                residual = gpu.layout_cast(
                    jnp.zeros((size,), jnp.float32), mma.LAYOUT.reduce(1)
                )
            initial = (initial, row_zeros, means, residual)
        if transpose and group_size > 1:
            gpu.barrier_wait(loaded)

        def broadcast_vector(buffer: Any, axis: int) -> jax.Array:
            """Expand row or column data to the shape of a score tile."""
            # dK/dV reverse the axes. Keep the statistics on the query axis
            # and the padding flags on the key axis in either orientation.
            values = gpu.load(buffer, (), layout=mma.LAYOUT.reduce(1 - axis))
            expanded = lax.broadcast_in_dim(values, shape, (axis,))
            return cast(jax.Array, gpu.layout_cast(expanded, mma.LAYOUT))

        def accumulate_head(head: jax.Array, gradients: Any) -> Any:
            """Add the contributions of one query head to the gradient tile."""
            start, stop = tiles.batch_bounds(batch, head, tile)
            src_head = head if transpose else head // group_size

            @pl.when(start < stop)
            def first_tile() -> None:
                """Load the first visible tile when this row has any visits."""
                fetch(
                    rhs,
                    stream,
                    tiles.tile_number(start) * size,
                    src_head,
                    ready.at[0],
                    transpose,
                    0,
                )

            if not transpose or group_size == 1:
                gpu.barrier_wait(loaded)

            if not transpose:
                # dQ already reads dY. Compute the softmax correction here and
                # send it together with the row normalizer to the dK/dV kernel.
                y = gpu.load(stream[1].at[1], (), layout=mma.LAYOUT)
                grad = gpu.load(fixed[1].at[0], (), layout=mma.LAYOUT)
                delta = jnp.sum(
                    y.astype(jnp.float32) * grad.astype(jnp.float32), axis=1
                )
                if not recompute_center:
                    statistics[0, 1] = delta
                gpu.commit_smem()  # type: ignore[no-untyped-call]
                if not recompute_center:
                    gpu.copy_smem_to_gmem(
                        statistics.at[0], packed_rows.at[batch, owner, tile]
                    )
                query_normalizer = broadcast_vector(statistics.at[0, 0], 0)
                query_correction = lax.broadcast_in_dim(delta, shape, (0,))

            def accumulate(
                position: jax.Array,
                state: Any,
                *,
                masked: bool = True,
                prefetch: bool | None = None,
            ) -> Any:
                """Add one tile's attention and score modifier gradients."""
                column = tiles.tile_number(position) * size
                slot = (position - start) & 1

                @pl.when(position + 1 < stop if prefetch is None else prefetch)
                def fetch_next() -> None:
                    """Fetch the next visible tile into the alternate buffer."""
                    upcoming = tiles.tile_number(position + 1) * size
                    fetch(
                        rhs,
                        stream,
                        upcoming,
                        src_head,
                        ready.at[1 - slot],
                        transpose,
                        1 - slot,
                    )

                gpu.barrier_wait(ready.at[slot])
                current = tuple(buf.at[slot] for buf in stream)

                query_axis = 1 if transpose else 0
                valid = jnp.asarray(True)
                if flags is not None:
                    valid = (
                        broadcast_vector(
                            flags.at[0 if transpose else slot], 1 - query_axis
                        )
                        != 0
                    )
                query, key = (j + column, i) if transpose else (i, j + column)
                visible = (
                    tiles.visibility(mask, query, key, head, valid) if masked else None
                )
                if transpose:
                    normalizer = broadcast_vector(statistics.at[slot, 0], 1)
                    correction = broadcast_vector(statistics.at[slot, 1], 1)
                else:
                    normalizer, correction = query_normalizer, query_correction

                operands = fixed[0].at[0], fixed[1].at[0]
                if modifier is None:
                    scale = math.log2(math.e) / math.sqrt(width)
                    return mma.accumulate_gradients(
                        state,
                        operands,
                        current,
                        lambda scores: probabilities(
                            scores * scale, normalizer, visible
                        ),
                        correction,
                        scratch,
                    )

                def normalize(scores: jax.Array) -> tuple[jax.Array, Any]:
                    """Recover probabilities and derivatives of the score modifier."""
                    logits, slope = modifier.derivatives(
                        modifier_inputs,
                        slot,
                        scores * (width**-0.5),
                        query,
                        key,
                        head,
                        mma.LAYOUT,
                        transpose,
                    )
                    return probabilities(
                        logits * math.log2(math.e), normalizer, visible
                    ), slope

                (p, slope), dp = mma.score_products(
                    operands, current, normalize, scratch
                )
                ds = p * (dp - correction)
                state, totals, means, residual = state
                # Each row belongs to one token. Sum over the streamed
                # tokens here and combine heads only after the final tile.
                score_slope, parameter_slopes, token_slopes = slope
                totals = jax.tree.map(
                    lambda total, derivative: total + jnp.sum(ds * derivative, axis=1),
                    totals,
                    (parameter_slopes, token_slopes),
                )
                if recompute_center:
                    # A softmax row has zero total score gradient. Any
                    # remainder measures the rounding error in Y · dY.
                    residual += jnp.sum(ds, axis=1)
                    means = jax.tree.map(
                        lambda mean, derivative: mean + jnp.sum(p * derivative, axis=1),
                        means,
                        (parameter_slopes, token_slopes),
                    )
                ds *= score_slope
                # dQ sums dS @ K. The transposed pass sums dS.T @ Q and P.T @ dY.
                score_product = (ds.astype(q.dtype), current[0])
                products = (
                    (score_product, (p.astype(q.dtype), current[1]))
                    if transpose
                    else (score_product,)
                )
                result = mma.accumulate(state, products, scratch)
                return result, totals, means, residual

            result = tiles.reduce_tiles(pad, start, stop, accumulate, gradients)
            if recompute_center:
                products, totals, means, residual = result
                # Correct each modifier gradient and pass the corrected
                # softmax term to dK/dV without replaying the tiles.
                totals = jax.tree.map(
                    lambda total, mean: total - residual * mean, totals, means
                )
                statistics[0, 1] = delta + residual
                gpu.commit_smem()  # type: ignore[no-untyped-call]
                gpu.copy_smem_to_gmem(
                    statistics.at[0], packed_rows.at[batch, owner, tile]
                )
                return products, totals, means, residual
            return result

        if transpose and group_size > 1:
            first = owner * group_size
            final = lax.fori_loop(first, first + group_size, accumulate_head, initial)
        else:
            final = accumulate_head(owner, initial)
        if modifier is not None:
            final, totals, _, _ = final
            buffers = jax.tree.leaves(modifier_sums)
            for buffer, total in zip(buffers, jax.tree.leaves(totals), strict=True):
                buffer[...] = total
            if buffers:
                gpu.commit_smem()  # type: ignore[no-untyped-call]
            for buffer, dst in zip(buffers, jax.tree.leaves(partials), strict=True):
                gpu.copy_smem_to_gmem(buffer, dst.at[batch, owner, pl.ds(row, size)])
        for n, out in enumerate(outputs):
            buf = fixed[n]
            value = mma.finish(final, n, scratch)
            if n == 0:
                value *= width**-0.5
            buf[0] = value.astype(q.dtype)
            gpu.commit_smem()  # type: ignore[no-untyped-call]
            gpu.copy_smem_to_gmem(buf.at[0], out.at[target])
        gpu.wait_smem_to_gmem(0)
