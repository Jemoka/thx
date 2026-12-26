"""Use CuTe to compute all three attention gradients on the JAX stream."""

from functools import cache
from typing import Any

import jax
import jax.numpy as jnp

from ...mask import Causal, CausalWindow, Mask
from .mask import BlockLists, MaskRule, schedule_causal_tiles, sparse_tensors
from .utils import flash_arch, heuristic_inputs


#### public functions ####


def flash_backward(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    out: jax.Array,
    dy: jax.Array,
    lse: jax.Array,
    mask: Mask,
    *,
    force: bool,
    padding_mask: jax.Array | None = None,
    blocks: BlockLists | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array] | None:
    """Compute the loss gradients for queries, keys and values on one GPU.

    FlashAttention reconstructs the probabilities from the scaled scores
    and the row sums saved in the forward pass. When several query heads
    share a key head, their contributions to the key and value gradients
    accumulate in float32 before conversion to the input dtype.

    Args:
        q: Forward queries shaped [batch, tokens, query heads, head width].
        k: Forward keys shaped [batch, tokens, key heads, head width].
        v: Forward values with the same shape as k.
        out: Attended values from the forward pass, with the shape of q.
        dy: Gradient of the loss with respect to out, with the same shape
            and dtype as out.
        lse: Float32 array shaped [batch, query heads, tokens]. Each entry
            is the natural log of the softmax denominator for one query.
        mask: The same visibility rule used in the forward pass.
        force: If True, try FlashAttention even when the automatic policy
            prefers native gradients for this GPU or window size.
        padding_mask: Optional [batch, tokens] flags. False hides a key.
        blocks: Given key and query tile sizes and the padding flags,
            list the query tiles that read all or part of each key tile.
            This reverses the direction of the forward traversal.

    Returns:
        Gradients in q, k, v order, each with the shape and dtype of its
        input. Returns None when this kernel is unavailable, the mask
        needs an unsupported tile layout or the policy prefers native Flex.
    """
    arch = flash_arch()
    sparse = padding_mask is not None or type(mask) not in (Mask, Causal, CausalWindow)
    if arch is None:
        return None
    batch, length, local_heads, width = q.shape
    if not force:
        # Use the SM100 kernel for plain full and causal attention.
        # Keep Mosaic gradients for windows and sparse tiles on these chips.
        if arch in (100, 103):
            if sparse or type(mask) is CausalWindow:
                return None
        elif arch not in (89, 90, 120):
            return None
        # With enough independent rows, native window gradients avoid
        # the extra FP32 conversion passes.
        if type(mask) is CausalWindow:
            rows = batch * local_heads * length
            if arch == 90 or rows >= 131072:
                native_window = 256
            elif arch == 120:
                native_window = 64 if width == 128 else 128
            elif width == 64:
                native_window = 64
            else:
                native_window = 128 if rows >= 65536 else 0
            if mask.window <= native_window:
                return None
    try:
        from cutlass.jax import cutlass_call
        from .vendor.config import (
            BwdConfig,
            BwdHeuristicInputs,
            select_bwd_config,
            sm120_bwd_fields,
        )
    except (ImportError, OSError):
        return None
    group = local_heads // k.shape[2]
    causal = not sparse and type(mask) is Causal
    left = mask.window - 1 if not sparse and type(mask) is CausalWindow else None
    inputs = BwdHeuristicInputs(
        **heuristic_inputs(arch, q, k),
        causal=causal,
        local=left is not None,
        use_block_sparsity=sparse,
        has_mask_mod=sparse,
        sparse_block_size_q=128 if sparse else None,
        sparse_block_size_kv=128 if sparse else None,
        requested_pack_gqa=0,
    )
    # The SM120 kernel inherits the SM80 MMA implementation. Dao's top-level
    # planner omits SM8x, but its four-warp 99 KiB configuration fits Ada.
    config = (
        BwdConfig(device_capacity=8, registers=None, **sm120_bwd_fields(inputs))
        if arch // 10 == 8
        else select_bwd_config(inputs)
    )
    lists = None
    if sparse:
        if blocks is None:
            return None
        # Each backward CTA owns one KV tile and visits Q tiles.
        lists = blocks(config.tile_n, config.tile_m, padding_mask)
        if lists is None:
            return None
    rule = None if lists is None else lists.rule
    launch = _make_backward_launcher(
        config, arch, q.dtype, width, group, causal, left, rule
    )
    rows = (length + config.tile_m - 1) // config.tile_m * config.tile_m
    stats = jax.ShapeDtypeStruct((batch, local_heads, rows), jnp.float32)  # type: ignore[no-untyped-call]
    dq_acc = jax.ShapeDtypeStruct((batch, local_heads, rows * width), jnp.float32)  # type: ignore[no-untyped-call]
    # Multiple query heads add to the same two fp32 buffers.
    zero = (
        jnp.zeros((batch, k.shape[2], length * width), jnp.float32)
        if group > 1
        else None
    )
    outputs: tuple[Any, ...] = (q, k, v, dq_acc, stats, stats)
    aliases = {}
    if zero is not None:
        outputs = (*outputs, zero, zero)
        aliases = {6: 6, 7: 7}
    result = cutlass_call(
        launch,
        output_shape_dtype=outputs,
        input_output_aliases=aliases,
        use_static_tensors=False,
        compile_key=launch,
    )(
        q,
        k,
        v,
        out,
        dy,
        lse,
        zero,
        zero,
        *((None, None, None) if lists is None else lists.operands()),
    )
    return result[0], result[1], result[2]


#### private functions ####


def _make_gradient_kernel(
    config: Any,
    arch: int,
    dtype: Any,
    width: int,
    group: int,
    causal: bool,
    local: bool,
    rule: MaskRule | None,
) -> Any:
    """Choose the GPU kernel that writes the expected gradient buffer layout."""
    common = dict(qhead_per_kvhead=group, is_causal=causal, is_local=local)
    if rule is not None:
        common.update(mask_mod=rule.predicate())
        if arch // 10 in (9, 10):
            common.update(has_aux_tensors=rule.padded or rule.packed_tile is not None)
    if arch // 10 == 10:
        from .vendor.flash_bwd_sm100 import FlashAttentionBackwardSm100

        return FlashAttentionBackwardSm100(
            width,
            width,
            tile_m=config.tile_m,
            tile_n=config.tile_n,
            spt=config.spt,
            registers=config.registers,
            Q_stage=config.num_stages_Q,
            dO_stage=config.num_stages_dO,
            fold_LSE_dPsum=config.fold_LSE_dPsum,
            **common,
        )

    common.update(
        SdP_swapAB=config.SdP_swapAB,
        dKV_swapAB=config.dKV_swapAB,
        dQ_swapAB=config.dQ_swapAB,
        AtomLayoutMSdP=config.AtomLayoutMSdP,
        AtomLayoutNdKV=config.AtomLayoutNdKV,
        AtomLayoutMdQ=config.AtomLayoutMdQ,
        num_threads=config.num_threads,
        V_in_regs=config.V_in_regs,
    )
    if arch == 90:
        from .vendor.flash_bwd_sm90 import FlashAttentionBackwardSm90

        return FlashAttentionBackwardSm90(
            dtype,
            width,
            width,
            tile_m=config.tile_m,
            tile_n=config.tile_n,
            spt=config.spt,
            registers=config.registers,
            Q_stage=config.num_stages_Q,
            dO_stage=config.num_stages_dO,
            PdS_stage=config.num_stages_PdS,
            dQ_single_wg=config.dQ_single_wg,
            hdim_multiple_of=config.hdim_multiple_of,
            **common,
        )
    if arch // 10 == 12:
        from .vendor.flash_bwd_sm120 import FlashAttentionBackwardSm120 as Backward
    else:
        from .vendor.flash_bwd import FlashAttentionBackwardSm80 as Backward

    return Backward(
        dtype,
        width,
        width,
        m_block_size=config.tile_m,
        n_block_size=config.tile_n,
        num_stages_Q=config.num_stages_Q,
        num_stages_dO=config.num_stages_dO,
        **common,
    )


@cache
def _make_backward_launcher(
    config: Any,
    arch: int,
    dtype: Any,
    width: int,
    group: int,
    causal: bool,
    left: int | None,
    rule: MaskRule | None,
) -> Any:
    """Build the CuTe entry point for the buffers passed by flash_backward."""
    import cutlass
    from cutlass import cute
    from cutlass.jax import jax_to_cutlass_dtype
    from .vendor.flash_bwd_preprocess import FlashAttentionBackwardPreprocess
    from .vendor.flash_bwd_postprocess import FlashAttentionBackwardPostprocess

    element = jax_to_cutlass_dtype(dtype)
    pre = FlashAttentionBackwardPreprocess(element, width, width, config.tile_m)
    main = _make_gradient_kernel(
        config, arch, element, width, group, causal, left is not None, rule
    )
    if config.device_capacity in (8, 9, 12):
        schedule_causal_tiles(main, rule, backward=True)
    q_order, kv_order = (
        main.accum_tile_orders(False, config.tile_n)
        if arch // 10 == 10
        else (None, None)
    )
    threads = config.num_wg * 128 if arch == 90 else 128
    post_q = FlashAttentionBackwardPostprocess(
        element,
        width,
        arch,
        config.tile_m,
        128 if config.dQ_single_wg else threads,
        config.AtomLayoutMdQ,
        config.dQ_swapAB,
        accum_order=q_order,
    )
    post_kv = FlashAttentionBackwardPostprocess(
        element,
        width,
        arch,
        config.tile_n,
        threads,
        config.AtomLayoutNdKV,
        config.dKV_swapAB,
        accum_order=kv_order,
    )
    scale = width**-0.5

    @cute.jit  # type: ignore[misc]
    def launch(
        stream: Any,
        q: Any,
        k: Any,
        v: Any,
        out: Any,
        dy: Any,
        lse: Any,
        dk_acc: Any,
        dv_acc: Any,
        partial: Any,
        counts: Any,
        indices: Any,
        dq: Any,
        dk: Any,
        dv: Any,
        dq_acc: Any,
        delta: Any,
        log2_lse: Any,
    ) -> None:
        """Prepare row statistics, accumulate gradients and convert their dtype."""
        pre(
            out,
            dy,
            delta,
            lse,
            log2_lse,
            dq_acc,
            None,
            None,
            None,
            None,
            None,
            cutlass.Float32(1.0),
            stream=stream,
        )
        blocks, aux = sparse_tensors(partial, counts, indices, rule)
        main(
            q,
            k,
            v,
            dy,
            log2_lse,
            delta,
            dq_acc,
            dk_acc if cutlass.const_expr(group > 1) else dk,
            dv_acc if cutlass.const_expr(group > 1) else dv,
            cutlass.Float32(scale),
            blocksparse_tensors=blocks,
            aux_data=aux,
            window_size_left=cutlass.Int32(left) if left is not None else None,
            window_size_right=cutlass.Int32(0) if left is not None else None,
            stream=stream,
        )
        post_q(dq_acc, dq, cutlass.Float32(scale), None, None, None, stream=stream)
        if cutlass.const_expr(group > 1):
            post_kv(dk_acc, dk, cutlass.Float32(scale), None, None, None, stream=stream)
            post_kv(dv_acc, dv, cutlass.Float32(1.0), None, None, None, stream=stream)

    return launch
