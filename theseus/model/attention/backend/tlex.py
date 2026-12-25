"""Tlex runs attention on TPU v6e.

    Unpadded causal attention at the measured shape  ->  streaming softmax
    Other ordinary scores and supported Softcap     ->  Splash
    Other score modifiers                           ->  one program per head

For causal attention, each block reads only the keys it can use.
Start the next query-key product while normalizing the current block.
Save one log sum per query to reconstruct probabilities in backward.

    queries       keys in forward       keys in backward
       0              [0]                      [0]
       1              [0] [1]                  [0 1]
       2              [0] [1] [2]              [0 1 2]

A modifier may need any key. Keep the head in vector memory
and recompute a block of scores for all three gradients.
Neither kernel writes a full score table to device memory.
"""

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, ClassVar, cast

from flax.linen import nowrap
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

from theseus.base.chip import SUPPORTED_CHIPS
from theseus.config import field

from ..mask import Causal, CausalWindow, Mask
from ..modifier import FetchWith
from .base import Inputs, ModifierInputs
from .builtin import Builtin
from .google import JaxTPU

if TYPE_CHECKING:
    from jax.experimental.pallas.ops.tpu import splash_attention as splash


class Tlex(JaxTPU):
    """Reuse each tile of attention probabilities for all three gradients.

    With default tiles, unpadded causal attention can run one program
    per head. It uses 256 queries per block. Explicit tile settings
    select Splash for unmodified scores.

    Splash can compute dQ separately or alongside dK and dV. The fused
    pass writes one partial dQ per key tile. Splash adds them at the end.
    Auto limits this to two partial results. It keeps separate passes for
    windows, unmeasured lengths and custom dQ tiles.

    The modifier kernel reads all keys for one head. Select query rows
    per tile with block_q for forward and block_q_dkv for backward.
    """

    NAME = "tlex"
    CHIPS = (SUPPORTED_CHIPS["tpu-v6e"],)
    DEFAULT_DENSE_MIN_TOKENS = 2048

    backward: str = field("architecture/attention/kernel/tlex/backward", default="auto")

    # This loop unrolls at compile time. Limit it to the sequence length
    # and head width measured on v6e. Other shapes use Splash.
    _CAUSAL_SHAPES: ClassVar[tuple[tuple[int, int], ...]] = ((2048, 128),)
    _CAUSAL_ROWS: ClassVar[int] = 256

    # Measured KV loads for the fused backward kernel on Trillium.
    # Leave the forward tile and its softmax reduction order unchanged.
    _FUSED_KV_LOADS: ClassVar[tuple[int, ...]] = (1024, 2048)

    def _splash_block_sizes(
        self, length: int, mask: Mask
    ) -> "splash.BlockSizes | None":
        """Preserve explicit tile sizes and bound the number of partial dQs."""
        if self.backward not in ("auto", "fused", "separate"):
            raise ValueError("Tlex backward must be auto, fused or separate")
        custom_dq = self.block_q_dq != "auto" or self.block_kv_dq != "auto"
        if custom_dq and self.backward == "fused":
            raise ValueError("Custom dQ tiles require a separate Splash backward pass")

        sizes = super()._splash_block_sizes(length, mask)
        if sizes is None or custom_dq or self.backward == "separate":
            return sizes

        load = sizes.block_kv_dkv
        if type(mask) in (Causal, Mask) and self.block_kv_dkv == "auto":
            # Pick the smallest measured load yielding one or two partial dQs.
            for candidate in self._FUSED_KV_LOADS:
                if length in (candidate, 2 * candidate):
                    load = candidate
                    break

        if self.backward == "auto" and (
            type(mask) not in (Causal, Mask)
            or load not in self._FUSED_KV_LOADS
            or length > 2 * load
        ):
            return sizes
        return replace(
            sizes,
            block_kv_dkv=load,
            block_q_dq=None,
            block_kv_dq=None,
            use_fused_bwd_kernel=True,
        )

    @classmethod
    def supports(cls, inputs: Inputs) -> bool:
        """Check the Splash and Tlex score kernels.

        Args:
            inputs: Validated heads, mask and optional score changes.

        Returns:
            True if either kernel can process these inputs.
        """
        if super().supports(inputs):
            return True
        modification = inputs.modification
        # Mosaic on v6e cannot pack FP32 scores into FP16 vectors.
        return (
            modification is not None
            and modification.module.activation_dtype != "float16"
            and inputs.q.shape[1] <= 2048
            and all(
                not jnp.shape(x) and jnp.result_type(x) == jnp.float32
                for x in jax.tree.leaves(modification.variables)
            )
            and cls._supports_self_attention_layout(inputs, widths=(64, 128, 256))
        )

    # Preserve the existing Flax scope when forwarding ordinary calls to Splash.
    @nowrap
    def compute(self, inputs: Inputs) -> jax.Array:
        """Run the causal kernel, Splash or a tiled score modifier.

        Args:
            inputs: This device's validated inputs.

        Returns:
            Values shaped [batch, queries, query heads, value width].

        Raises:
            ValueError: The backward mode or a tile setting is invalid.
        """
        if inputs.modification is None:
            q, k, v = inputs.q, inputs.k, inputs.v
            tile_settings = (
                self.block_q,
                self.block_kv,
                self.block_q_dq,
                self.block_kv_dq,
                self.block_q_dkv,
                self.block_kv_dkv,
                self.block_kv_compute,
                self.block_kv_dkv_compute,
            )
            if (
                type(inputs.mask) is Causal
                and inputs.offset is None
                and inputs.padding_mask is None
                and q.shape == k.shape == v.shape
                and (q.shape[1], q.shape[-1]) in self._CAUSAL_SHAPES
                and q.dtype == k.dtype == v.dtype == jnp.bfloat16
                and self.backward == "auto"
                and all(tile == "auto" for tile in tile_settings)
            ):
                self.log_selection("tlex (causal)")
                return self._compute_causal_attention(inputs)
            return super().compute(inputs)
        if super().supports(inputs):
            return super().compute(inputs)
        if self.backward not in ("auto", "fused", "separate"):
            raise ValueError("Tlex backward must be auto, fused or separate")

        length = inputs.q.shape[1]
        tiles = self.block_sizes(length)
        kv_tiles = (
            self.block_kv,
            self.block_kv_dkv,
            self.block_kv_compute,
            self.block_kv_dkv_compute,
        )
        if (
            self.backward == "separate"
            or self.block_q_dq != "auto"
            or self.block_kv_dq != "auto"
        ):
            reason = "the score kernel computes all gradients together"
        elif any(width not in ("auto", length) for width in kv_tiles):
            reason = "the score kernel loads all keys for one head"
        elif tiles is None or any(
            width not in ("auto", 128, 256)
            for width in (self.block_q, self.block_q_dkv)
        ):
            reason = (
                "score query tiles must have 128 or 256 rows and divide the sequence"
            )
        else:
            self.log_selection("tlex (score modifier)")
            return self._compute_modified_attention(inputs)
        self.warn_fallback(self.NAME, reason)
        return Builtin.compute(self, inputs)

    @staticmethod
    def _dot(x: jax.Array, y: jax.Array, axes: tuple[int, int] = (1, 0)) -> jax.Array:
        """Contract one axis from each matrix and accumulate in FP32."""
        left, right = axes
        return jax.lax.dot_general(
            x, y, (((left,), (right,)), ((), ())), preferred_element_type=jnp.float32
        )

    # ---- Causal attention ---------------------------------------------

    @staticmethod
    def _compute_causal_attention(
        inputs: Inputs, *, interpret: bool = False
    ) -> jax.Array:
        """Assign one whole head to each program and save one log sum per row."""
        q, k, v = inputs.q, inputs.k, inputs.v
        batch, length, heads, width = q.shape
        chip = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_V6E, 1)
        shape: Callable[..., jax.ShapeDtypeStruct] = jax.ShapeDtypeStruct
        tensor = shape((batch, heads, length, width), q.dtype)
        log_sums = shape((batch, heads, chip.num_sublanes, length), jnp.float32)

        def head(x: jax.Array | jax.ShapeDtypeStruct) -> pl.BlockSpec:
            return pl.BlockSpec((None, None, *x.shape[2:]), lambda b, h: (b, h, 0, 0))

        def run(
            kernel: Callable[..., None],
            outputs: tuple[jax.ShapeDtypeStruct, ...],
            *args: jax.Array,
        ) -> tuple[jax.Array, ...]:
            call = pl.pallas_call(
                kernel,
                grid=(batch, heads),
                in_specs=tuple(map(head, args)),
                out_specs=tuple(map(head, outputs)),
                out_shape=outputs,
                compiler_params=pltpu.CompilerParams(
                    dimension_semantics=("parallel", "parallel"),
                    fuse_transposed_lhs_in_matmul=True,
                ),
                name="tlex" + kernel.__name__,
                interpret=interpret,
            )
            return cast(tuple[jax.Array, ...], call(*args))

        def forward(
            q: jax.Array, k: jax.Array, v: jax.Array
        ) -> tuple[jax.Array, tuple[jax.Array, ...]]:
            y, lse = run(Tlex._causal_forward, (tensor, log_sums), q, k, v)
            return y, (q, k, v, y, lse)

        def backward(
            saved: tuple[jax.Array, ...], dy: jax.Array
        ) -> tuple[jax.Array, ...]:
            return run(Tlex._causal_backward, (tensor,) * 3, *saved, dy)

        @jax.custom_vjp
        def attend(q: jax.Array, k: jax.Array, v: jax.Array) -> jax.Array:
            return forward(q, k, v)[0]

        attend.defvjp(forward, backward)
        # Match the scale and layout of the Splash inputs.
        q = q * (width**-0.5)
        return attend(q.swapaxes(1, 2), k.swapaxes(1, 2), v.swapaxes(1, 2)).swapaxes(
            1, 2
        )

    @staticmethod
    def _mask_future_keys(scores: jax.Array, *, transposed: bool) -> jax.Array:
        """Mask the upper triangle of the last square in a causal prefix."""
        row = jax.lax.broadcasted_iota(jnp.int32, scores.shape, 0)
        col = jax.lax.broadcasted_iota(jnp.int32, scores.shape, 1)
        offset = abs(scores.shape[0] - scores.shape[1])
        keep = row <= col + offset if transposed else row + offset >= col
        return jnp.where(keep, scores, -jnp.inf)

    @staticmethod
    def _rows_in_lanes(values: jax.Array, repeats: int) -> jax.Array:
        """Lay out one scalar per query for transposed scores in backward."""
        repeated = jnp.broadcast_to(
            values[:, None], (values.size, Tlex.DEFAULT_BLOCK_SIZE)
        )
        return repeated.T[:repeats, :]

    @staticmethod
    def _causal_forward(
        q: jax.Ref, k: jax.Ref, v: jax.Ref, out: jax.Ref, lse: jax.Ref
    ) -> None:
        """Read only past keys. Start the next product before updating softmax."""
        rows = Tlex._CAUSAL_ROWS
        for start in range(0, q.shape[0], rows):
            region = pl.ds(start, rows)
            query = q[region, :]
            queued = None
            running: tuple[jax.Array, jax.Array, jax.Array] | None = None
            for key in range(0, start + rows, rows):
                keys = pl.ds(key, rows)
                scores = (
                    Tlex._dot(query, k[keys, :], (1, 1)) if queued is None else queued
                )
                if key == start:
                    scores = Tlex._mask_future_keys(scores, transposed=False)
                else:
                    queued = Tlex._dot(query, k[pl.ds(key + rows, rows), :], (1, 1))
                peak = scores.max(axis=1)
                if running is not None:
                    peak = jnp.maximum(peak, running[0])
                weights = jnp.exp(scores - peak[:, None])
                total = weights.sum(axis=1)
                numerator = jax.lax.dot(weights, v[keys, :].astype(jnp.float32))
                if running is not None:
                    # Put all prior values on the new softmax scale.
                    last_peak, last_total, last_numerator = running
                    scale = jnp.exp(last_peak - peak)
                    last_total *= scale
                    last_numerator *= scale[:, None]
                    total += last_total
                    numerator += last_numerator
                running = peak, total, numerator
            out[region, :] = (numerator * (1.0 / total)[:, None]).astype(out.dtype)
            lse[:, region] = Tlex._rows_in_lanes(peak + jnp.log(total), lse.shape[0])

    @staticmethod
    def _causal_backward(
        q: jax.Ref,
        k: jax.Ref,
        v: jax.Ref,
        out: jax.Ref,
        lse: jax.Ref,
        dy: jax.Ref,
        dq: jax.Ref,
        dk: jax.Ref,
        dv: jax.Ref,
    ) -> None:
        """Reconstruct each causal prefix once and accumulate dK and dV in FP32."""
        rows = Tlex._CAUSAL_ROWS
        dkeys: dict[int, jax.Array] = {}
        dvalues: dict[int, jax.Array] = {}
        for start in range(0, q.shape[0], rows):
            end = start + rows
            region = pl.ds(start, rows)
            query, upstream = q[region, :], dy[region, :]
            delta = (
                out[region, :].astype(jnp.float32) * upstream.astype(jnp.float32)
            ).sum(axis=1)
            delta = Tlex._rows_in_lanes(delta, lse.shape[0])[:1, :]
            normalizer = lse[:1, region]
            keys = pl.ds(0, end)
            key, value = k[keys, :], v[keys, :]
            scores = Tlex._dot(key, query, (1, 1))
            scores = Tlex._mask_future_keys(scores, transposed=True)
            p = jnp.exp(scores - normalizer)
            dp = Tlex._dot(value, upstream, (1, 1))
            ds = (p * (dp - delta)).astype(q.dtype)
            dk_tile = Tlex._dot(ds, query)
            dv_tile = Tlex._dot(p.astype(q.dtype), upstream)
            dq_tile = Tlex._dot(ds, key, (0, 0))

            # Each new tile contributes to every earlier key. Write the
            # completed gradients only when the last query has contributed.
            for first in range(0, end, rows):
                piece = slice(first, first + rows)
                dkey, dvalue = dk_tile[piece, :], dv_tile[piece, :]
                dkeys[first] = dkey if first == start else dkeys[first] + dkey
                dvalues[first] = dvalue if first == start else dvalues[first] + dvalue
                if end == q.shape[0]:
                    target = pl.ds(first, rows)
                    dk[target, :] = dkeys[first].astype(dk.dtype)
                    dv[target, :] = dvalues[first].astype(dv.dtype)
            dq[region, :] = dq_tile.astype(dq.dtype)

    # ---- Attention with score modifiers -------------------------------

    def _compute_modified_attention(
        self, inputs: Inputs, *, interpret: bool = False
    ) -> jax.Array:
        """Batch the single-head score kernel over groups and examples."""
        mask = inputs.mask
        assert isinstance(mask, Mask) and inputs.modification is not None
        first_head = inputs.query_heads.first if inputs.query_heads else None
        rows = self._tile_length(self.block_q, self.DEFAULT_BLOCK_SIZE)
        grad_rows = self._tile_length(self.block_q_dkv, self.DEFAULT_BLOCK_SIZE)
        modification = inputs.modification

        @jax.custom_vjp
        def attend(head_inputs: tuple[Any, ...]) -> jax.Array:
            return cast(
                jax.Array, Tlex._run_score_kernel(head_inputs, mask, rows, interpret)
            )

        def forward(args: tuple[Any, ...]) -> tuple[jax.Array, tuple[Any, ...]]:
            return attend(args), args

        def backward(args: tuple[Any, ...], dy: jax.Array) -> tuple[tuple[Any, ...]]:
            dq, dk, dv, dp, dt = Tlex._run_score_kernel(
                args, mask, grad_rows, interpret, dy
            )
            gradients = ModifierInputs(
                modification.module,
                jax.tree.map(lambda x: x[0, 0], dp),
                jax.tree.map(lambda x: x[0, :], dt),
            )
            return ((dq, dk, dv, None, None, gradients),)

        attend.defvjp(forward, backward)
        # Each query head owns its dQ. Reverse-mode batching sums over heads
        # sharing K/V, over heads sharing token data and over all shared weights.
        batch, length, count, width = inputs.q.shape
        groups = inputs.k.shape[2]
        q = inputs.q.swapaxes(1, 2).reshape(batch, groups, -1, length, width)
        head = jnp.arange(count, dtype=jnp.int32).reshape(groups, -1)
        if first_head is not None:
            head += first_head

        per_head = jax.vmap(attend, in_axes=((0, None, None, None, 0, None),))
        per_group = jax.vmap(per_head, in_axes=((0, 0, 0, None, 0, None),))
        token_axes = ModifierInputs(modification.module, None, 0)
        per_batch = jax.vmap(per_group, in_axes=((0, 0, 0, 0, None, token_axes),))
        args = (
            q,
            inputs.k.swapaxes(1, 2),
            inputs.v.swapaxes(1, 2),
            inputs.padding_mask,
            head,
            modification,
        )
        return per_batch(args).reshape(batch, count, length, width).swapaxes(1, 2)

    @staticmethod
    def _score_probabilities(
        operands: tuple[Any, ...],
        mask: Mask,
        start: jax.Array,
        rows: int,
    ) -> tuple[jax.Array, Any, pl.Slice]:
        """Compute probabilities and per-entry derivatives on the same key span."""
        q, k, _, padding, head_ref, modification = operands
        head = head_ref[0, 0]
        length = k.shape[0]
        region = pl.ds(start, rows)
        # For a local window, a tile reads its own rows and the preceding
        # window - 1 keys. Round the span to complete TPU vector lanes.
        if type(mask) is CausalWindow:
            history = (
                pl.cdiv(mask.window - 1, Tlex.DEFAULT_BLOCK_SIZE)
                * Tlex.DEFAULT_BLOCK_SIZE
            )
            length = min(length, rows + history)
        first_key: int | jax.Array = 0
        if length < k.shape[0]:
            # The window moves in whole tiles. Mosaic needs this alignment
            # explicitly because it cannot infer it through maximum().
            first_key = pl.multiple_of(
                jnp.maximum(start + rows - length, 0), Tlex.DEFAULT_BLOCK_SIZE
            )
        keys = pl.Slice(first_key, length)
        shape = rows, length
        i = jax.lax.broadcasted_iota(jnp.int32, shape, 0) + start
        j = jax.lax.broadcasted_iota(jnp.int32, shape, 1) + first_key
        visible = jnp.broadcast_to(jnp.asarray(mask(i, j, head=head), jnp.bool_), shape)
        if padding is not None:
            visible &= padding[:1, keys] != 0
        query = modification.module.FETCH_WITH is FetchWith.QUERY
        tokens = jax.tree.map(
            lambda x: jnp.broadcast_to(x[:1, region], (length, rows)).T
            if query
            else jnp.broadcast_to(x[:1, keys], shape),
            modification.data,
        )
        params = jax.tree.map(lambda x: x[0, 0], modification.variables)
        raw = Tlex._dot(q[region, :], k[keys, :].T) * (q.shape[-1] ** -0.5)

        def apply(
            score: jax.Array, params: Any, data: Any, i: jax.Array, j: jax.Array
        ) -> jax.Array:
            # A modifier can replace a score with a key bias or a constant.
            value = modification.module.apply(
                params, score, i, j, head=head, modifications=data
            )
            return jnp.broadcast_to(jnp.asarray(value, jnp.float32), score.shape)

        one = jax.value_and_grad(apply, argnums=(0, 1, 2))
        axes = (0, None, 0, 0, 0)
        row = jax.vmap(one, in_axes=axes)
        score, derivatives = jax.vmap(row, in_axes=axes)(raw, params, tokens, i, j)
        masked = jnp.where(visible, score, -3.4e38)
        weights = jnp.where(
            visible, jnp.exp(masked - jnp.max(masked, axis=1, keepdims=True)), 0.0
        )
        total = jnp.maximum(weights.sum(axis=1, keepdims=True), 1.0)
        return weights / total, derivatives, keys

    @staticmethod
    def _forward_kernel(
        operands: tuple[Any, ...], out: Any, *, mask: Mask, rows: int
    ) -> None:
        """Write one output tile at a time, retaining no score table."""
        _, _, v, *_ = operands

        def attend(tile: jax.Array, _: None) -> None:
            start = tile * rows
            p, _, keys = Tlex._score_probabilities(operands, mask, start, rows)
            result = Tlex._dot(p.astype(v.dtype), v[keys, :])
            out[pl.ds(start, rows), :] = result.astype(out.dtype)

        jax.lax.fori_loop(0, v.shape[0] // rows, attend, None)

    @staticmethod
    def _score_gradients(
        probabilities: jax.Array,
        dp: jax.Array,
        derivatives: tuple[jax.Array, Any, Any],
        query: bool,
    ) -> tuple[jax.Array, Any, Any]:
        """Apply the softmax VJP and accumulate shared sensitivities in FP32."""
        dscore, dweight, ddata = derivatives
        # Using a BF16 output dotted with dY instead of this mean gives a
        # spurious gradient for a modifier that shifts every key equally.
        mean = (probabilities * dp).sum(axis=1, keepdims=True)
        grad = probabilities * (dp - mean)
        visible = probabilities > 0

        def weighted(x: jax.Array) -> jax.Array:
            # A derivative can be undefined at a masked token, for example log(0).
            return jnp.where(visible, grad * x, 0.0)

        def center(x: jax.Array) -> jax.Array:
            # Gradients through softmax sum to zero across keys. Subtract
            # the same value from each term to keep small differences.
            anchor = jnp.max(jnp.where(visible, x, -jnp.inf), axis=1, keepdims=True)
            return weighted(x - anchor)

        params = jax.tree.map(lambda x: center(x).sum(), dweight)
        tokens = jax.tree.map(center if query else weighted, ddata)
        return weighted(dscore), params, tokens

    @staticmethod
    def _backward_kernel(
        operands: tuple[Any, ...],
        dy: Any,
        dq: Any,
        dk: Any,
        dv: Any,
        dparams: Any,
        dtokens: Any,
        dkey: Any,
        dvalue: Any,
        *,
        mask: Mask,
        rows: int,
    ) -> None:
        """Accumulate one head's key, value, token and shared-weight gradients."""
        q, k, v, _, _, modification = operands
        length, width = k.shape
        query = modification.module.FETCH_WITH is FetchWith.QUERY

        def accumulate(tile: jax.Array, params: Any) -> Any:
            start = tile * rows
            region = pl.ds(start, rows)
            p, derivatives, keys = Tlex._score_probabilities(
                operands, mask, start, rows
            )
            upstream = dy[region, :]
            dp = Tlex._dot(upstream, v[keys, :].T)
            ds, dw, dtile = Tlex._score_gradients(p, dp, derivatives, query)
            ds *= width**-0.5
            # Two BF16 products retain the low bits when dQ cancels across keys.
            primary = ds.astype(q.dtype)
            correction = (ds - primary.astype(jnp.float32)).astype(q.dtype)
            key = k[keys, :]
            dq[region, :] = (
                Tlex._dot(primary, key) + Tlex._dot(correction, key)
            ).astype(q.dtype)
            dkey[keys, :] += Tlex._dot(primary.T, q[region, :])
            dvalue[keys, :] += Tlex._dot(p.T.astype(q.dtype), upstream)
            for dst, dt in zip(
                jax.tree.leaves(dtokens), jax.tree.leaves(dtile), strict=True
            ):
                if query:
                    dst[:, region] = dt.T.sum(axis=0, keepdims=True)
                else:
                    dst[:, keys] += dt.sum(axis=0, keepdims=True)
            return jax.tree.map(jnp.add, params, dw)

        dkey[...] = jnp.zeros_like(dkey)
        dvalue[...] = jnp.zeros_like(dvalue)
        if not query:
            for dst in jax.tree.leaves(dtokens):
                dst[...] = jnp.zeros_like(dst)
        params = jax.tree.map(lambda _: jnp.zeros((), jnp.float32), dparams)
        params = jax.lax.fori_loop(0, length // rows, accumulate, params)
        dk[...] = dkey[...].astype(k.dtype)
        dv[...] = dvalue[...].astype(v.dtype)
        for dst, dp in zip(
            jax.tree.leaves(dparams), jax.tree.leaves(params), strict=True
        ):
            dst[...] = jnp.broadcast_to(dp, dst.shape)

    @staticmethod
    def _run_score_kernel(
        operands: tuple[Any, ...],
        mask: Mask,
        rows: int,
        interpret: bool,
        dy: jax.Array | None = None,
    ) -> Any:
        """Place scalar weights in scalar memory and token vectors in vector memory."""
        q, k, v, padding, head, modification = operands
        length, width = q.shape

        # A single row holds the complete token vector. Only the scalar
        # head index and shared parameters need an aligned scalar buffer.
        chip = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_V6E, 1)
        scalar_shape = (chip.num_sublanes, 1)

        def align(x: jax.Array) -> jax.Array:
            return x[None, :] if x.ndim else jnp.broadcast_to(x, scalar_shape)

        valid = None if padding is None else align(padding.astype(jnp.int32))
        aligned = q, k, v, valid, align(head), jax.tree.map(align, modification)

        def layout(x: jax.Array) -> pl.BlockSpec:
            space = pltpu.SMEM if x.shape == scalar_shape else pltpu.VMEM
            return pl.BlockSpec(memory_space=space)

        specs = jax.tree.map(layout, aligned)
        output = jax.ShapeDtypeStruct.like(q)
        if dy is None:
            return pl.pallas_call(
                partial(Tlex._forward_kernel, mask=mask, rows=rows),
                in_specs=(specs,),
                out_shape=output,
                interpret=interpret,
                name="tlex_modifier_forward",
            )(aligned)

        shape: Callable[..., jax.ShapeDtypeStruct] = jax.ShapeDtypeStruct
        params = jax.tree.map(
            lambda _: shape((1, chip.num_lanes), jnp.float32), modification.variables
        )
        tokens = jax.tree.map(
            lambda _: shape((1, length), jnp.float32), modification.data
        )
        return pl.pallas_call(
            partial(Tlex._backward_kernel, mask=mask, rows=rows),
            in_specs=(specs, specs[0]),
            out_shape=(output, output, output, params, tokens),
            scratch_shapes=[pltpu.VMEM((length, width), jnp.float32)] * 2,
            interpret=interpret,
            name="tlex_modifier_vjp",
        )(aligned, dy)
