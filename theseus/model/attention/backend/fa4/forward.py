"""Compute attention and save per-query softmax statistics on the JAX stream."""

from functools import cache
from typing import Any, cast

import jax
import jax.numpy as jnp

from ...mask import Causal, CausalWindow, Mask
from .mask import BlockLists, MaskRule, schedule_causal_tiles, sparse_tensors
from .utils import FlashLSE, flash_arch, heuristic_inputs


#### public functions ####


def flash_forward(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    mask: Mask,
    *,
    force: bool,
    padding_mask: jax.Array | None = None,
    blocks: BlockLists | None = None,
) -> tuple[jax.Array, FlashLSE] | None:
    """Compute self-attention and save the softmax denominator for each query.

    Each query reads the keys allowed by the mask. FlashAttention computes
    the scores, normalizes them and mixes the values in one GPU kernel.
    The saved row sums let the backward pass recover the probabilities
    without storing a matrix of scores.

    Args:
        q: Queries shaped [batch, tokens, query heads, head width].
        k: Keys shaped [batch, tokens, key heads, head width]. The number
            of query heads must be a multiple of the number of key heads.
        v: Values with the same shape as k. All three inputs share one
            data type, either float16 or bfloat16.
        mask: Rule that determines which keys each query can read. Full,
            causal and sliding-window attention use built-in kernel bounds.
        force: If True, try FlashAttention even for short windows where
            Flex would normally choose another kernel.
        padding_mask: Optional [batch, tokens] flags. False hides a key.
        blocks: Given query and key tile sizes and the padding flags,
            list the full and partial key tiles each query tile can read.
            Required for custom masks and padded inputs.

    Returns:
        The attended values, with the shape and dtype of q, and a FlashLSE
        containing the natural log of each query's softmax denominator.
        Returns None if the device or software cannot run the kernel, the
        mask cannot be represented by the supplied lists, or the automatic
        policy prefers a different kernel.
    """
    arch = flash_arch()
    if arch is None:
        return None
    # Small windows can finish in fewer native tiles and use native
    # gradients. A direct FA4 request always tries both CuTe calls.
    if not force and type(mask) is CausalWindow:
        if (arch == 90 and mask.window <= 128) or (
            arch == 89 and q.shape[-1] == 64 and mask.window <= 64
        ):
            return None
    try:
        from cutlass.jax import cutlass_call
        from cutlass.utils.hardware_info import HardwareInfo
        from .vendor.config import FwdHeuristicInputs, select_fwd_config
    except (ImportError, OSError):
        return None

    batch, length, local_heads, width = q.shape
    sparse = padding_mask is not None or type(mask) not in (Mask, Causal, CausalWindow)
    causal = not sparse and type(mask) is Causal
    left = mask.window - 1 if not sparse and type(mask) is CausalWindow else None
    config = select_fwd_config(
        FwdHeuristicInputs(
            **heuristic_inputs(arch, q, k),
            num_sms=HardwareInfo().get_device_multiprocessor_count(),
            causal=causal,
            local=left is not None,
            window_size_left=left,
            window_size_right=0 if left is not None else None,
            use_block_sparsity=sparse,
            has_mask_mod=sparse,
            sparse_mask_per_head=sparse,
            has_lse=True,
            sparse_q_block_size=128 if sparse and arch == 90 else None,
            # On Ada, halve Q rows to keep more independent CTAs in flight.
            requested_tile_m=64 if arch == 89 else None,
            requested_num_splits=1,
            pack_gqa=False,
        )
    )
    lists = None
    if sparse:
        if blocks is None:
            return None
        lists = blocks(config.tile_m * config.q_stage, config.tile_n, padding_mask)
        if lists is None:
            return None

    rule = None if lists is None else lists.rule
    launch = _make_forward_launcher(
        config, q.dtype, width, local_heads // k.shape[2], causal, left, rule
    )
    out, lse = cutlass_call(
        launch,
        output_shape_dtype=(
            jax.ShapeDtypeStruct(q.shape, q.dtype),  # type: ignore[no-untyped-call]
            jax.ShapeDtypeStruct((batch, local_heads, length), jnp.float32),  # type: ignore[no-untyped-call]
        ),
        use_static_tensors=False,
        compile_key=launch,
    )(q, k, v, *((None, None, None) if lists is None else lists.operands()))
    return cast(jax.Array, out), FlashLSE(lse)


#### private functions ####


@cache
def _make_forward_launcher(
    config: Any,
    dtype: Any,
    width: int,
    group: int,
    causal: bool,
    left: int | None,
    rule: MaskRule | None,
) -> Any:
    """Build the CuTe entry point for the buffers passed by flash_forward."""
    import cutlass
    from cutlass import cute
    from cutlass.jax import jax_to_cutlass_dtype

    options = dict(is_causal=causal, is_local=left is not None, qhead_per_kvhead=group)
    if rule is not None:
        options.update(
            mask_mod=rule.predicate(),
            has_aux_tensors=rule.padded or rule.packed_tile is not None,
        )
    if config.device_capacity == 10:
        from .vendor.flash_fwd_sm100 import FlashAttentionForwardSm100

        forward = FlashAttentionForwardSm100(width, width, config=config, **options)
    else:
        if config.device_capacity == 9:
            from .vendor.flash_fwd_sm90 import (
                FlashAttentionForwardSm90 as Forward,
            )

            options.update(
                num_stages=2,
                registers=config.registers,
                intra_wg_overlap=config.intra_wg_overlap,
                mma_pv_is_rs=config.mma_pv_is_rs,
            )
        elif config.device_capacity == 12:
            from .vendor.flash_fwd_sm120 import (
                FlashAttentionForwardSm120 as Forward,
            )
        else:
            from .vendor.flash_fwd import FlashAttentionForwardSm80 as Forward

        forward = Forward(
            jax_to_cutlass_dtype(dtype),
            width,
            width,
            pack_gqa=False,
            tile_m=config.tile_m,
            tile_n=config.tile_n,
            **options,
        )

    if config.device_capacity in (8, 9, 12):
        schedule_causal_tiles(forward, rule, backward=False)

    @cute.jit  # type: ignore[misc]
    def launch(
        stream: Any,
        q: Any,
        k: Any,
        v: Any,
        partial: Any,
        counts: Any,
        indices: Any,
        out: Any,
        lse: Any,
    ) -> None:
        """Write attended values and log denominators on the supplied CUDA stream."""
        blocks, aux = sparse_tensors(partial, counts, indices, rule)
        forward(
            q,
            k,
            v,
            out,
            lse,
            width**-0.5,
            blocksparse_tensors=blocks,
            aux_data=aux,
            window_size_left=cutlass.Int32(left) if left is not None else None,
            window_size_right=cutlass.Int32(0) if left is not None else None,
            stream=stream,
        )

    return launch
