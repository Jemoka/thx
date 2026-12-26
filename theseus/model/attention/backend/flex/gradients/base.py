"""Compute gradients for attention and any learned changes to its scores.

Each GPU thread block adds the contributions for the rows it owns.
After the kernels finish, JAX combines the partial gradients of shared
weights and token data.
"""

from functools import partial
import math
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp

from theseus.model.utils import using_chip
from theseus.model.utils.softmax import probabilities
from ....mask import Causal, Mask
from ....modifier import FetchWith
from ...base import ModifierInputs, QueryHeads
from ...fa4.utils import FlashLSE
from ..base import FlexAttention, Gradients, GradientTiles
from ..blocks import block_lists
from .mosaic import Mosaic
from .trt import Triton


#### public functions ####


def tiled_gradients(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    y: jax.Array,
    dy: jax.Array,
    padding_mask: jax.Array | None,
    mask: Mask,
    log_normalizer: jax.Array | FlashLSE,
    *,
    tiles: GradientTiles = GradientTiles(),
    query_heads: QueryHeads | None = None,
    interpret: bool = False,
    modification: ModifierInputs | None = None,
) -> Gradients:
    """Differentiate self-attention using the row sums saved during the forward pass.

    Each kernel reconstructs the probabilities of the visible keys from
    the scores and the saved softmax denominator. The forward and backward
    kernels may use different logarithm bases. This function converts the
    saved values when the two passes use different conventions.

    Args:
        q: Query heads shaped [batch, tokens, query heads, features].
        k: Keys shaped [batch, tokens, key heads, features].
        v: Values with the same shape as k.
        y: Output from the forward pass.
        dy: Gradient of the loss with respect to y.
        padding_mask: [batch, tokens] flags. True marks real keys.
        mask: Chooses which keys each query can read.
        log_normalizer: One float32 log denominator per batch item, query
            head and query token. A FlashLSE stores natural logarithms.
            An ordinary array stores base-two logarithms.
        tiles: Block sizes and implementation choice.
        query_heads: Global head count and the first local query head.
        interpret: Run Triton operations through the JAX interpreter.
            Use this for correctness tests on CPU.
        modification: Optional score modifier, weights and token data.

    Returns:
        Gradients for q, k and v, followed by modifier gradients
        when a modifier was supplied.
    """
    heads = query_heads or QueryHeads(q.shape[2])
    implementation = tiles.implementation
    raw = isinstance(log_normalizer, FlashLSE)
    if (
        not interpret
        and not tiles.has_custom_triton_settings
        and (implementation == "fa4" or (implementation == "auto" and raw))
    ):
        from ...fa4.backward import flash_backward

        force = implementation == "fa4" or tiles.forward == "fa4"
        if modification is None:
            lse = (
                log_normalizer.values
                if isinstance(log_normalizer, FlashLSE)
                else log_normalizer * math.log(2)
            )
            # A padded full or causal row has a simple reverse traversal
            # even when very few real keys remain.
            short_run = padding_mask is not None and type(mask) in (Mask, Causal)
            result = flash_backward(
                q,
                k,
                v,
                y,
                dy,
                lse,
                mask,
                force=force,
                padding_mask=padding_mask,
                blocks=partial(
                    block_lists,
                    mask,
                    q.shape,
                    heads,
                    transpose=True,
                    min_tokens=0 if force or short_run else 512,
                ),
            )
            if result is not None:
                FlexAttention.log_selection("flex backward (fa4)")
                return result
        if force:
            FlexAttention.log_fallback(
                "fa4 backward", "the device or mask needs native gradients", "flex"
            )
    if isinstance(log_normalizer, FlashLSE):
        log_normalizer = log_normalizer.log2()
    args = (q, k, v, y, dy, padding_mask, mask, log_normalizer)
    modifier = None if modification is None else ModifierVJP(modification, heads.first)
    if using_chip(*FlexAttention.TRITON_CHIPS):
        if implementation == "mosaic":
            FlexAttention.log_fallback(
                "Mosaic backward", "this GPU requires Triton for Flex", "Triton"
            )
        implementation = "triton"
    if interpret or tiles.has_custom_triton_settings or implementation == "triton":
        FlexAttention.log_selection("flex backward (triton)")
        return Triton(tiles, interpret=interpret).compute(
            *args, query_heads=heads, modifier=modifier
        )

    mma = FlexAttention.matrix_products().backward
    FlexAttention.log_selection(f"flex backward (mosaic, {mma.__name__})")
    return Mosaic(mma).compute(*args, query_heads=heads, modifier=modifier)


#### public classes ####


class ModifierVJP(NamedTuple):
    """Differentiate a function that changes attention scores before softmax.

    The query gradient pass also computes gradients for learned weights
    and per-query data. The key and value pass handles per-key data and
    adds contributions from all query heads that share a key head.

    Attributes:
        modification: Function applied to the scores, its learned weights
            and any extra data provided for individual queries or keys.
        first_head: Global index of the first query head on this device.
            None means that local head numbers already match the model.
    """

    modification: ModifierInputs
    first_head: jax.Array | None

    #### public methods ####

    def partials(
        self, batch: int, heads: int, length: int, width: int, *, query: bool
    ) -> Any:
        """Describe the gradient buffers the kernel needs for one pass.

        Args:
            batch: Number of examples.
            heads: Local heads in this pass.
            length: Tokens per example.
            width: Queries per parameter sum. Mosaic stores one per row.
            query: True for the query pass, False for the key-value pass.

        Returns:
            Two trees of float32 buffer specifications, one for shared
            parameters and one for per-token data. Either can be None
            if this pass has no gradients of that kind.
        """
        side = FetchWith.QUERY if query else FetchWith.KEYVALUE
        data = (
            self.modification.data
            if self.modification.module.FETCH_WITH is side
            else None
        )
        params = self.modification.variables if query else None
        return (
            jax.tree.map(
                lambda _: jax.ShapeDtypeStruct(  # type: ignore[no-untyped-call]
                    (batch, heads, length // width), jnp.float32
                ),
                params,
            ),
            jax.tree.map(
                lambda _: jax.ShapeDtypeStruct((batch, heads, length), jnp.float32),  # type: ignore[no-untyped-call]
                data,
            ),
        )

    @staticmethod
    def zeros(partials: Any, width: int) -> Any:
        """Create zero-valued accumulators for one tile's modifier gradients.

        Args:
            partials: Parameter and token output shapes from partials().
            width: Tokens in the tile.

        Returns:
            An FP32 scalar per weight and vector per token input.
        """
        return (
            jax.tree.map(lambda _: jnp.zeros((), jnp.float32), partials[0]),
            jax.tree.map(lambda _: jnp.zeros((width,), jnp.float32), partials[1]),
        )

    def apply(
        self,
        scores: jax.Array,
        variables: Any,
        data: Any,
        i: jax.Array,
        *,
        j: jax.Array,
        head: jax.Array,
    ) -> jax.Array:
        """Apply a score modifier to one tile before computing softmax.

        Per-query data is shared along each row. Per-key data is shared
        down each column. Both gradient passes use this same convention.

        Args:
            scores: Scaled dot products for one tile.
            variables: Modifier weights.
            data: Token data for these queries or keys.
            i: Query indices.
            j: Key indices.
            head: Global query head index.

        Returns:
            Modified FP32 scores with the input shape.
        """
        module = self.modification.module
        query = module.FETCH_WITH is FetchWith.QUERY
        values = jax.tree.map(lambda x: x[:, None] if query else x[None, :], data)
        logits = cast(
            jax.Array,
            module.apply(
                variables,
                scores,
                i[:, None],
                j[None, :],
                head=head,
                modifications=values,
            ),
        )
        return jnp.broadcast_to(logits, scores.shape).astype(jnp.float32)

    def accumulate(
        self,
        sums: Any,
        scores: jax.Array,
        dp: jax.Array,
        visible: jax.Array,
        normalizer: jax.Array,
        batch: jax.Array,
        head: jax.Array,
        i: jax.Array,
        j: jax.Array,
        rows: Any,
        columns: Any,
        *,
        center: bool = False,
    ) -> tuple[jax.Array, jax.Array, Any]:
        """Recover attention probabilities and add this tile's modifier gradients.

        The softmax derivative for one key depends on all the other keys
        a query reads. When center is True, keep the per-query sums needed
        to finish that correction after visiting the last tile.

        Args:
            sums: Parameter and token sums from earlier tiles.
            scores: Scaled dot products before the modifier.
            dp: Incoming gradient for the attention probabilities.
            visible: Boolean table. True allows a query-key pair.
            normalizer: Saved base-two log sum of exponentials per query.
            batch: Example index.
            head: Device-local query head index.
            i: Query indices.
            j: Key indices.
            rows: Slice selecting this tile's query data.
            columns: Slice selecting this tile's key data.
            center: Keep separate sums per query for the softmax correction.

        Returns:
            Probabilities, score gradients and updated modifier sums.
        """
        module = self.modification.module
        query = module.FETCH_WITH is FetchWith.QUERY
        region = rows if query else columns
        data = jax.tree.map(lambda x: x[batch, region], self.modification.data)
        variables = jax.tree.map(lambda x: x[()], self.modification.variables)
        if self.first_head is not None:
            head = head + self.first_head[()]
        if center:
            # A shared scalar needs its derivative for each query until
            # that query has seen all keys. vmap keeps those sums separate.
            weights = jax.tree.map(lambda x: jnp.broadcast_to(x, i.shape), variables)
            if query:
                data = jax.tree.map(lambda x: x[:, None], data)
            modify_rows = jax.vmap(
                partial(self.apply, j=j, head=head),
                in_axes=(0, 0, 0 if query else None, 0),
            )
            logits, pullback = jax.vjp(
                lambda logits, params, tokens: modify_rows(
                    logits, params, tokens, i[:, None]
                ),
                scores[:, None, :],
                weights,
                data,
            )
            p = probabilities(
                logits[:, 0, :] * math.log2(math.e), normalizer[:, None], visible
            )
            ds, params, tokens = pullback((p * dp)[:, None, :])
            _, pmeans, tmeans = pullback(p[:, None, :])
            if query:
                tokens = jax.tree.map(lambda x: x[:, 0], tokens)
                tmeans = jax.tree.map(lambda x: x[:, 0], tmeans)
            else:
                tokens = tmeans = None
            totals, means, residual, mass = sums
            return (
                p,
                ds[:, 0, :],
                (
                    jax.tree.map(jnp.add, totals, (params, tokens)),
                    jax.tree.map(jnp.add, means, (pmeans, tmeans)),
                    residual + jnp.sum(p * dp, axis=1),
                    mass + jnp.sum(p, axis=1),
                ),
            )

        modify = partial(self.apply, i=i, j=j, head=head)
        logits, pullback = jax.vjp(modify, scores, variables, data)
        p = probabilities(logits * math.log2(math.e), normalizer[:, None], visible)
        ds, dparams, dtokens = pullback(p * dp)
        params, tokens = sums
        if params is not None:
            params = jax.tree.map(jnp.add, params, dparams)
        if tokens is not None:
            tokens = jax.tree.map(jnp.add, tokens, dtokens)
        return p, ds, (params, tokens)

    @staticmethod
    def store(
        partials: Any,
        sums: Any,
        batch: jax.Array,
        head: jax.Array,
        tile: jax.Array,
        region: Any,
    ) -> None:
        """Write one tile's gradient sums into its own part of the output.

        Args:
            partials: Destination buffers for parameter and token sums.
            sums: Completed sums for this tile.
            batch: Example index.
            head: Device-local head index.
            tile: Index for the parameter sums.
            region: Slice for the token sums.
        """
        for refs, values, index in zip(partials, sums, (tile, region), strict=True):
            for dst, value in zip(
                jax.tree.leaves(refs), jax.tree.leaves(values), strict=True
            ):
                dst[batch, head, index] = value

    def reduce(self, query: Any, key: Any) -> ModifierInputs:
        """Combine contributions to each shared weight and each token.

        A shared scalar weight receives contributions from all examples,
        heads and tiles. Token data keeps its batch and token axes and
        only needs a sum across heads.

        Args:
            query: Parameter sums and any query data gradients.
            key: Partial gradients for key data.

        Returns:
            Shared weight gradients and token gradients summed across heads.
        """
        variables = jax.tree.map(
            lambda x, w: x.sum().astype(w.dtype), query[0], self.modification.variables
        )
        tokens = query[1] if query[1] is not None else key[1]
        data = jax.tree.map(lambda x: x.sum(axis=1), tokens)
        return ModifierInputs(self.modification.module, variables, data)
