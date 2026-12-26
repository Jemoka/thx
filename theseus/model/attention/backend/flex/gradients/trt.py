"""Run Flex on Triton.

Triton.forward streams K and V to compute Y and a log sum per query.
Triton.compute runs two kernels in order. The first computes dQ and
refines each softmax correction for learned scores. The second reads it
and sums dK and dV across all query heads that share the same keys.
"""

from dataclasses import dataclass
from functools import partial
import math
from typing import Any, TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton

from theseus.model.utils import current_chip, softmax
from ....mask import Mask
from ....modifier import FetchWith
from ...base import QueryHeads
from ..base import Gradients, GradientTiles
from ..tiles import TileList


if TYPE_CHECKING:
    from .base import ModifierVJP


#### public classes ####


@dataclass(frozen=True)
class Triton:
    """Compute attention and its gradients with Triton on one GPU.

    Attributes:
        tiles: Tile dimensions, warp count and pipeline depth.
        interpret: Execute the same tile loops in the JAX interpreter
            for tests without a compatible GPU.
    """

    tiles: GradientTiles
    interpret: bool = False

    #### public methods ####

    @staticmethod
    def launch_grid(
        k: jax.Array,
        tiles: TileList,
        heads: int,
        modifier: "ModifierVJP | None",
        *,
        backward: bool,
    ) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        """Choose the launch grid and the program axes for tile, batch and head.

        Triton advances the first axis fastest. For modified scores,
        start the longest rows across the whole batch when their keys
        and values fit in L2. With fewer than half as many KV heads as
        SMs, even one block per SM puts neighboring rows in flight.

        For larger batches, forward can still start the longest rows of
        one example together. Otherwise, run neighboring tiles of a head
        together to reuse the same keys. Backward also reads gradients,
        so prefer this order when the batch exceeds L2.

        Args:
            k: Keys shaped [batch, tokens, key heads, features].
            tiles: Traversal for the fixed query or key tile.
            heads: Number of heads processed by this kernel on this device.
            modifier: Optional changes to the scores and their derivatives.
            backward: True for a gradient kernel that also reads dY.

        Returns:
            The three grid dimensions and the axis numbers that select a
            tile, batch item and head, respectively.
        """
        batch, length, kv_heads, width = k.shape
        row_tiles = length // tiles.rows
        tiles_first = (row_tiles, batch, heads), (0, 1, 2)
        if modifier is None:
            return tiles_first

        across_batch = (heads, batch, row_tiles), (2, 1, 0)
        chip = current_chip()
        if not chip or not chip.l2_cache_bytes or not chip.sm_count:
            return across_batch

        keys = length
        if tiles.history is not None and tiles.lookahead is not None:
            span = tiles.history + tiles.rows - 1 + tiles.lookahead
            keys = min(length, span)
        kv_bytes = 2 * kv_heads * keys * width * k.dtype.itemsize
        if (
            batch * kv_bytes <= chip.l2_cache_bytes
            or 2 * batch * kv_heads < chip.sm_count
        ):
            return across_batch
        if (
            not backward
            and kv_bytes <= chip.l2_cache_bytes
            and 2 * heads < chip.sm_count
        ):
            return (heads, row_tiles, batch), (1, 2, 0)
        return tiles_first

    def forward(
        self,
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        padding_mask: jax.Array | None,
        mask: Mask,
        *,
        query_heads: QueryHeads,
        modifier: "ModifierVJP | None" = None,
        save_normalizer: bool = False,
    ) -> tuple[jax.Array, jax.Array | None]:
        """Compute attention one key tile at a time.

        Args:
            q: Query heads shaped [batch, tokens, query heads, features].
            k: Keys shaped [batch, tokens, key heads, features].
            v: Values with the same shape as k.
            padding_mask: [batch, tokens] flags. True marks real keys.
            mask: Chooses which keys each query can read.
            query_heads: Global head count and the first local query head.
            modifier: Optional score modifier and its token data.
            save_normalizer: Keep row totals for the backward pass.

        Returns:
            Values with the shape of q, plus the FP32 base-two log sum
            of exponentials per query when requested. Otherwise None.
        """
        batch, length, heads, _ = q.shape
        # Reuse each key for two query tiles and halve the keys per fetch.
        # Keep one tile when the last pair would cross the sequence end.
        width = self.tiles.width
        rows = width if length % (2 * width) else 2 * width
        keys = TileList.new(mask, length, query_heads, rows, width // 2)
        if padding_mask is not None and modifier is None:
            keys = keys.padded(padding_mask, heads)
        logsum = (
            jax.ShapeDtypeStruct((batch, heads, length), jnp.float32)  # type: ignore[no-untyped-call]
            if save_normalizer
            else None
        )
        grid, axes = self.launch_grid(k, keys, heads, modifier, backward=False)
        kernel = pl.pallas_call(
            partial(self._attention, mask=mask, axes=axes),
            name="attention",
            grid=grid,
            out_shape=(q, logsum),
            compiler_params=triton.CompilerParams(
                num_warps=self.tiles.warps, num_stages=self.tiles.stages
            ),
            interpret=self.interpret,
        )
        return cast(
            tuple[jax.Array, jax.Array | None],
            kernel(q, k, v, padding_mask, keys, modifier),
        )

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
        """Compute dQ over key tiles, then dK and dV over query tiles.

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
        tiles = self.tiles
        b, t, h, _ = q.shape
        # Each softmax row subtracts sum(p * dP). With y = p @ V this
        # equals sum(y * dy), so neither pass needs to store all the weights.
        delta = jnp.sum(y.astype(jnp.float32) * dy.astype(jnp.float32), axis=-1)
        query_sums = (
            modifier.partials(b, h, t, tiles.width, query=True) if modifier else None
        )
        center_gradients = modifier is not None and bool(
            jax.tree.leaves(modifier.modification)
        )
        if center_gradients:
            query_sums = (
                query_sums,
                jax.ShapeDtypeStruct((b, t, h), jnp.float32),  # type: ignore[no-untyped-call]
            )
        config = triton.CompilerParams(num_warps=tiles.warps, num_stages=tiles.stages)
        keys = TileList.new(mask, t, query_heads, tiles.width, tiles.width)
        queries = TileList.new(
            mask, t, query_heads, tiles.width, tiles.width, transpose=True
        )
        if padding_mask is not None and modifier is None:
            keys = keys.padded(padding_mask, h)
            queries = queries.padded(padding_mask, h, transpose=True)
        query_grid, query_axes = self.launch_grid(k, keys, h, modifier, backward=True)
        key_grid, key_axes = self.launch_grid(
            k, queries, k.shape[2], modifier, backward=True
        )
        dq, dq_extra = pl.pallas_call(
            partial(self._query_gradient, mask=mask, axes=query_axes),
            grid=query_grid,
            out_shape=(q, query_sums),
            compiler_params=config,
            interpret=self.interpret,
        )(q, k, v, dy, delta, padding_mask, keys, log_normalizer, modifier)
        if center_gradients:
            dq_extra, delta = dq_extra
        dk, dv, dk_extra = pl.pallas_call(
            partial(self._key_value_gradients, mask=mask, axes=key_axes),
            grid=key_grid,
            out_shape=(
                k,
                v,
                modifier.partials(b, k.shape[2], t, tiles.width, query=False)
                if modifier
                else None,
            ),
            compiler_params=config,
            interpret=self.interpret,
        )(q, k, v, dy, delta, padding_mask, queries, log_normalizer, modifier)
        if modifier is not None:
            return dq, dk, dv, modifier.reduce(dq_extra, dk_extra)
        return dq, dk, dv

    @staticmethod
    def tile_probabilities(
        scores: jax.Array, visible: jax.Array, normalizer: jax.Array, width: int
    ) -> jax.Array:
        """Recover the softmax probabilities of one score tile.

        Args:
            scores: Query-key dot products before scaling.
            visible: Boolean tile. False assigns zero probability.
            normalizer: Base-two logarithm of each query's denominator
                over all visible keys, saved during the forward pass.
            width: Number of features in one query or key vector.

        Returns:
            Float32 probabilities with the same shape as scores.
        """
        scaled = scores * (math.log2(math.e) / math.sqrt(width))
        return jnp.exp2(jnp.where(visible, scaled - normalizer[:, None], -jnp.inf))

    #### private methods ####

    @staticmethod
    def _attention(
        q: Any,
        k: Any,
        v: Any,
        padding_mask: Any,
        tiles: TileList,
        modifier: "ModifierVJP | None",
        output: Any,
        log_normalizer: Any,
        *,
        mask: Mask,
        axes: tuple[int, int, int],
    ) -> None:
        """Keep Q in registers while scanning visible KV tiles."""
        tile, batch, head = (pl.program_id(i) for i in axes)
        tile = tiles.query_tile(tile)
        group = head // (q.shape[2] // k.shape[2])
        width = q.shape[-1]
        rows = pl.ds(tile * tiles.rows, tiles.rows)
        query = q[batch, rows, head, :]
        if modifier is not None:
            global_head = (
                head if modifier.first_head is None else head + modifier.first_head[()]
            )
            features = modifier.modification.data
            variables = jax.tree.map(lambda x: x[()], modifier.modification.variables)
            by_query = modifier.modification.module.FETCH_WITH is FetchWith.QUERY
            if by_query:
                tokens = jax.tree.map(lambda x: x[batch, rows], features)
        i = tile * tiles.rows + jnp.arange(tiles.rows)
        start, stop = tiles.batch_bounds(batch, head, tile, tile * tiles.rows)

        def accumulate(
            position: jax.Array,
            state: Any,
            *,
            masked: bool = True,
            prefetch: bool | None = None,
        ) -> Any:
            """Add a visible key tile to the running softmax and value sum."""
            index = tiles.tile_number(position)
            columns = pl.ds(index * tiles.columns, tiles.columns)
            keys = k[batch, columns, group, :]
            values = v[batch, columns, group, :]
            j = index * tiles.columns + jnp.arange(tiles.columns)
            valid = (
                jnp.asarray(True)
                if padding_mask is None
                else padding_mask[batch, columns][None, :]
            )
            visible = tiles.visibility(mask, i[:, None], j[None, :], head, valid)
            maximum, total, numerator = state
            scores = triton.dot(query, keys.T)
            if modifier is not None:
                data = (
                    tokens
                    if by_query
                    else jax.tree.map(lambda x: x[batch, columns], features)
                )
                scores = modifier.apply(
                    scores * (width**-0.5), variables, data, i=i, j=j, head=global_head
                )
            # Plain scores are scaled inside softmax, just as in the backward pass.
            maximum, total, scale, weights = softmax.update(
                scores,
                visible if masked else None,
                maximum,
                total,
                width if modifier is None else 1,
            )
            return (
                maximum,
                total,
                numerator * scale[:, None]
                + triton.dot(weights.astype(q.dtype), values),
            )

        initial = (
            jnp.full((tiles.rows,), -jnp.inf, jnp.float32),
            jnp.zeros((tiles.rows,), jnp.float32),
            jnp.zeros((tiles.rows, width), jnp.float32),
        )
        maximum, total, numerator = tiles.reduce_tiles(
            padding_mask, start, stop, accumulate, initial
        )
        denominator = jnp.maximum(total, 1.0)
        output[batch, rows, head, :] = (numerator / denominator[:, None]).astype(
            q.dtype
        )
        if log_normalizer is not None:
            log_normalizer[batch, head, rows] = jnp.where(
                total > 0, maximum + jnp.log2(denominator), 0.0
            )

    @staticmethod
    def _query_gradient(
        q: Any,
        k: Any,
        v: Any,
        dy: Any,
        delta: Any,
        padding_mask: Any,
        tiles: TileList,
        log_normalizer: Any,
        modifier: "ModifierVJP | None",
        dq: Any,
        row_data: Any,
        *,
        mask: Mask,
        axes: tuple[int, int, int],
    ) -> None:
        """Compute dQ and accumulate one gradient per parameter and query tile."""
        tile, batch, head = (pl.program_id(i) for i in axes)
        tile = tiles.query_tile(tile)
        group = head // (q.shape[2] // k.shape[2])
        width = q.shape[-1]
        rows = pl.ds(tile * tiles.rows, tiles.rows)
        query = q[batch, rows, head, :]
        grad = dy[batch, rows, head, :]
        correction = delta[batch, rows, head]
        normalizer = log_normalizer[batch, head, rows]
        i = tile * tiles.rows + jnp.arange(tiles.rows)
        start, stop = tiles.batch_bounds(batch, head, tile)
        center_gradients = modifier is not None and bool(
            jax.tree.leaves(modifier.modification)
        )

        def accumulate(position: jax.Array, state: Any) -> Any:
            """Add one key tile's contribution to the query gradients."""
            index = tiles.tile_number(position)
            columns = pl.ds(index * tiles.rows, tiles.rows)
            keys = k[batch, columns, group, :]
            values = v[batch, columns, group, :]
            j = index * tiles.rows + jnp.arange(tiles.rows)
            valid = (
                jnp.asarray(True)
                if padding_mask is None
                else padding_mask[batch, columns][None, :]
            )
            visible = tiles.visibility(mask, i[:, None], j[None, :], head, valid)
            dquery, sums = state
            if modifier is None:
                weights = Triton.tile_probabilities(
                    triton.dot(query, keys.T), visible, normalizer, width
                )
                ds = weights * (triton.dot(grad, values.T) - correction[:, None])
            else:
                _, ds, sums = modifier.accumulate(
                    sums,
                    triton.dot(query, keys.T) * (width**-0.5),
                    triton.dot(grad, values.T) - correction[:, None],
                    visible,
                    normalizer,
                    batch,
                    head,
                    i,
                    j,
                    rows,
                    columns,
                    center=center_gradients,
                )
            return dquery + triton.dot(ds.astype(keys.dtype), keys), sums

        if center_gradients:
            row_data, row_delta = row_data
            zeros = jnp.zeros((tiles.rows,), jnp.float32)
            partials = jax.tree.map(lambda _: zeros, row_data)
            sums: Any = (partials, partials, zeros, zeros)
        else:
            sums = modifier.zeros(row_data, tiles.rows) if modifier else None
        dquery, sums = jax.lax.fori_loop(
            start, stop, accumulate, (jnp.zeros((tiles.rows, width)), sums)
        )
        if center_gradients:
            totals, means, residual, mass = sums
            # Correct the rounding of Y * dY with sum(P * (dP - Y * dY)).
            # Keep one correction per query until the parameter reduction.
            shift = residual / jnp.where(mass > 0, mass, 1.0)
            params, tokens = jax.tree.map(
                lambda total, mean: total - mean * shift, totals, means
            )
            row_delta[batch, rows, head] = correction + shift
            sums = (jax.tree.map(jnp.sum, params), tokens)
        if modifier is not None:
            modifier.store(row_data, sums, batch, head, tile, rows)
        dq[batch, rows, head, :] = (dquery * (width**-0.5)).astype(q.dtype)

    @staticmethod
    def _key_value_gradients(
        q: Any,
        k: Any,
        v: Any,
        dy: Any,
        delta: Any,
        padding_mask: Any,
        tiles: TileList,
        log_normalizer: Any,
        modifier: "ModifierVJP | None",
        dk: Any,
        dv: Any,
        partials: Any,
        *,
        mask: Mask,
        axes: tuple[int, int, int],
    ) -> None:
        """Accumulate all query heads sharing one KV tile before a single HBM write."""
        tile, batch, group = (pl.program_id(i) for i in axes)
        heads_per_group = q.shape[2] // k.shape[2]
        width = q.shape[-1]
        columns = pl.ds(tile * tiles.rows, tiles.rows)
        keys = k[batch, columns, group, :]
        values = v[batch, columns, group, :]
        j = tile * tiles.rows + jnp.arange(tiles.rows)
        valid = (
            jnp.asarray(True)
            if padding_mask is None
            else padding_mask[batch, columns][None, :]
        )

        def accumulate_head(
            head: jax.Array, gradients: tuple[jax.Array, jax.Array, Any]
        ) -> tuple[jax.Array, jax.Array, Any]:
            """Add all queries on one head that can read the current key tile."""
            start, stop = tiles.batch_bounds(batch, head, tile)

            def accumulate(
                position: jax.Array, state: tuple[jax.Array, jax.Array, Any]
            ) -> tuple[jax.Array, jax.Array, Any]:
                """Add a query tile's contribution to the key and value gradients."""
                dk_tile, dv_tile, sums = state
                index = tiles.tile_number(position)
                rows = pl.ds(index * tiles.rows, tiles.rows)
                query = q[batch, rows, head, :]
                grad = dy[batch, rows, head, :]
                correction = delta[batch, rows, head]
                normalizer = log_normalizer[batch, head, rows]
                i = index * tiles.rows + jnp.arange(tiles.rows)
                visible = tiles.visibility(mask, i[:, None], j[None, :], head, valid)
                if modifier is None:
                    weights = Triton.tile_probabilities(
                        triton.dot(query, keys.T), visible, normalizer, width
                    )
                    ds = weights * (triton.dot(grad, values.T) - correction[:, None])
                else:
                    weights, ds, sums = modifier.accumulate(
                        sums,
                        triton.dot(query, keys.T) * (width**-0.5),
                        triton.dot(grad, values.T) - correction[:, None],
                        visible,
                        normalizer,
                        batch,
                        head,
                        i,
                        j,
                        rows,
                        columns,
                    )
                dk_tile += triton.dot(ds.astype(query.dtype).T, query)
                dv_tile += triton.dot(weights.astype(grad.dtype).T, grad)
                return dk_tile, dv_tile, sums

            return jax.lax.fori_loop(start, stop, accumulate, gradients)  # type: ignore[no-any-return]

        zeros = jnp.zeros((tiles.rows, width))
        sums = modifier.zeros(partials, tiles.rows) if modifier else None
        if heads_per_group == 1:
            dkeys, dvalues, sums = accumulate_head(group, (zeros, zeros, sums))
        else:
            first = group * heads_per_group
            dkeys, dvalues, sums = jax.lax.fori_loop(
                first, first + heads_per_group, accumulate_head, (zeros, zeros, sums)
            )
        if modifier is not None:
            modifier.store(partials, sums, batch, group, tile, columns)
        dk[batch, columns, group, :] = (dkeys * (width**-0.5)).astype(k.dtype)
        dv[batch, columns, group, :] = dvalues.astype(v.dtype)
