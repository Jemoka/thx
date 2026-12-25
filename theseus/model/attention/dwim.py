"""Dispatch a fast attention kernel.

# Configuration
dwim chooses a kernel to run attetion. There's a backend="[blah]"
flag for choosing what backend runs. Since we hate indecision
you can also set backend="auto".

When you do this dwim reads THESEUS_ATTN_BACKEND. If that's ALSO
"auto", then you will play the game below (see "So what does auto do?").

# Example

>>> import jax.numpy as jnp
>>> from theseus.model.attention import dwim
>>> from theseus.model.attention.backend.base import Inputs
>>> from theseus.model.attention.mask import Causal
>>> q = k = v = jnp.ones((1, 512, 4, 128), dtype=jnp.bfloat16)
>>> padding_mask = jnp.arange(512)[None, :] >= 64
>>> inputs = Inputs.new(q, k, v, mask=Causal(), padding_mask=padding_mask)
>>> out = dwim(inputs, backend="auto")
>>> out.shape
(1, 512, 4, 128)

# Implementations available to auto

- `Reference` / `Dense JAX` - full QK^T matrix in standard JAX.
- `XLA` - JAX's built-in `jax.nn.dot_product_attention` with implementation="xla".
- `cuDNN` - NVIDIA's fused GPU attention kernel.
- `Flex (Mosaic)` / `Flex (Triton)` - Theseus GPU attention, one block at a time.
- `Splash` - JAX's blockwise attention kernel for TPUs.
- `Tlex (causal)` - Theseus TPU attention that skips future keys.
- `Tlex (scores)` - Theseus TPU attention with custom score modifiers.

# So what does auto do?
Its time to play 2026's hit Family Friendly Christmas game:
"which kernel runs under what conditions?"

At a high level, the goals of this system is to 1) recognize that
cuDNN seems to perform the best when things are "very regular", and
jump to optimised kernels for specialized cases only when we have
seen an improvement emperically (see README for Flex's implementation).

In part, this is because cuDNN will grow and be updated faster than
we can update Flex due to us being not full time NVIDIA engineers.

## Annotations
Q, K and V are queries, keys and values.
Each has shape [batch, tokens, heads, features per head].
T counts query tokens. D counts features per query head.
mask selects query-key pairs. padding_mask marks real key tokens.

## The Game
Start at 1. Read each section from top to bottom.
Follow the first box with any matching line.
A box on the right names the kernel.

1. Start here

+-------------------------------------------------+        +------------------+
| Q and V feature counts differ per head          |------> |    Reference     |
+-------------------------------------------------+        +------------------+
| THESEUS_PURE_JAX=1                              |
| mask is a boolean array                         |
| offset is set, even zero                        |------> Go to 4 (Builtin)
| Q and K have different token counts             |
| T is not divisible by 128                       |
+-------------------------------------------------+
| GPU                                             |------> Go to 2 (GPU)
+-------------------------------------------------+
| TPU v4, v5e, v5p or v6e                         |------> Go to 3 (TPU)
+-------------------------------------------------+
| otherwise                                       |------> Go to 4 (Builtin)
+-------------------------------------------------+

2. GPU

Plain means padding_mask=None and modifier=None.
Even an all-True padding_mask counts as present.
A narrow window means CausalWindow with window <= 128 and no modifier.
N counts keys per device. N = batch size * K heads * T.

+-------------------------------------------------+
| dtype is neither FP16 nor BF16                  |
| D outside {64, 128}                             |
| any modifier parameter is not scalar            |------> Go to 4 (Builtin)
| plain Mask()                                    |
| plain Causal() on B100, B200 or B300            |
+-------------------------------------------------+        +------------------+
| H100, H200, GH200, B100, B200 or B300           |------> |  Flex (Mosaic)   |
+-------------------------------------------------+        +------------------+
| L40, L40S or RTX 6000 Ada                       |------> Go to 2a
+-------------------------------------------------+        +------------------+
| RTX PRO 6000 Blackwell with a narrow window     |------> |  Flex (Triton)   |
+-------------------------------------------------+        +------------------+
| GB10 or RTX PRO 6000 Blackwell                  |------> Go to 2b
+-------------------------------------------------+
| otherwise                                       |------> Go to 4 (Builtin)
+-------------------------------------------------+

2a. L40, L40S and RTX 6000 Ada

+-------------------------------------------------+
| modifier present                                |------> Go to 2b
+-------------------------------------------------+
| type(mask) is not Causal                        |
| padding_mask=None                               |------> Go to 4 (Builtin)
+-------------------------------------------------+        +------------------+
| Q and K have equal head counts                  |        |                  |
| D = 64 and T >= 2048                            |------> |  Flex (Triton)   |
| D = 128 and T >= 4096                           |        |                  |
+-------------------------------------------------+        +------------------+
| otherwise                                       |------> Go to 4 (Builtin)
+-------------------------------------------------+

2b. Check the modifier

+-------------------------------------------------+
| no modifier                                     |
| N < 8192                                        |------> Go to 4 (Builtin)
| N * T < 16777216                                |
+-------------------------------------------------+        +------------------+
| otherwise                                       |------> |  Flex (Triton)   |
+-------------------------------------------------+        +------------------+

3. TPU

TPU requires BF16. Other types go to 4.
Splash requires all three conditions.
- D is 128 or 256.
- mask is Mask(), Causal() or CausalWindow(...).
- modifier is absent or Softcap.

The Tlex score kernel requires all four conditions.
- TPU v6e with exactly 2048 tokens.
- D is 64, 128 or 256.
- A modifier is present. Its parameters are FP32 scalars.
- The modifier activation dtype excludes FP16.

MHA means Q and K have equal head counts.

+-------------------------------------------------+        +------------------+
| only the Tlex score conditions hold             |------> |  Tlex (scores)   |
+-------------------------------------------------+        +------------------+
| neither set of conditions holds                 |------> Go to 4 (Builtin)
+-------------------------------------------------+        +------------------+
| Softcap                                         |        |                  |
| CausalWindow with T >= 2048 and window <= 128   |------> |      Splash      |
+-------------------------------------------------+        +------------------+
| any other CausalWindow                          |------> Go to 4 (Builtin)
+-------------------------------------------------+        +------------------+
| v4, v5e or v5p                                  |------> |      Splash      |
+-------------------------------------------------+        +------------------+
| T < 2048 or T not divisible by 512              |------> Go to 4 (Builtin)
+-------------------------------------------------+        +------------------+
| plain Causal(), T = 2048, D = 128, MHA          |------> |  Tlex (causal)   |
+-------------------------------------------------+        +------------------+
| otherwise                                       |------> |      Splash      |
+-------------------------------------------------+        +------------------+

4. Builtin

cuDNN requires all five conditions.
- A GPU from section 2, or one listed here.
  A100, A5000, A6000, RTX 3090, RTX 5090.
- FP16 or BF16.
- Equal, even Q and K token counts.
- D <= 128 and divisible by eight.
- Mask(), or Causal() with offset=None, or CausalWindow with
  offset=None, window > 1 and no modifier.

For FP16, any value of one indicates a vector.
- D
- K token count
- T * (Q heads / K heads)

+-------------------------------------------------+        +------------------+
| modifier present and not ALiBi                  |------> |    Dense JAX     |
+-------------------------------------------------+        +------------------+
| all cuDNN conditions hold                       |------> |      cuDNN       |
+-------------------------------------------------+        +------------------+
| FP16 on CPU or with a vector                    |------> |    Dense JAX     |
+-------------------------------------------------+        +------------------+
| otherwise                                       |------> |       XLA        |
+-------------------------------------------------+        +------------------+

# Some numbers

    Flex            Mosaic on Hopper, Triton on RTX PRO 6000 Blackwell.
    cuDNN           NVIDIA's fused attention through JAX 0.10.2.
    Flex + graph    XLA replays the Flex kernels using a CUDA graph.
    cuDNN + graph   XLA replays both cuDNN calls using a CUDA graph.
    TE              Megatron Core 0.16.1 with NVIDIA Transformer Engine 2.22.0.
    TE + graph      PyTorch replays both passes using fixed buffers.

## Hoppers

One H100 NVL, BF16, causal attention.
Batch size 1, 16 heads, 128 features per head. No padding or dropout.
We timed forward and backward from Q, K and V, excluding projections.
We set `backend="flex"` and `backend="cudnn"` explicitly.
For these inputs, `backend="auto"` selects Flex.
We discarded timings when another GPU client was detected.

Median time over 21 runs after warmup (ms, lower is better)

    +--------+--------------------------------------------------+----------------------+
    | Shape  |                     Theseus                      |       Megatron       |
    +--------+---------+--------------+---------+---------------+---------+------------+
    | Tokens |    Flex | Flex + graph |   cuDNN | cuDNN + graph |      TE | TE + graph |
    +--------+---------+--------------+---------+---------------+---------+------------+
    |  1,024 |   0.219 |        0.213 |   0.250 |         0.266 |   1.078 |      0.107 |
    |  4,096 |   0.982 |        0.985 |   0.891 |         0.898 |   0.982 |      0.729 |
    |  8,192 |   3.197 |        3.161 |   2.787 |         2.737 |   2.714 |      2.556 |
    | 16,384 |  11.052 |       11.083 |   9.566 |         9.597 |   9.226 |      9.301 |
    | 32,768 |  44.522 |       44.294 |  36.954 |        36.997 |  37.207 |     38.443 |
    +--------+---------+--------------+---------+---------------+---------+------------+

Peak GPU memory above Q, K, V and the incoming gradient (MiB, lower is better)
This includes the output and gradients. JAX memory preallocation was off.
For TE + graph, we measured memory during capture.

    +--------+--------------------------------------------------+----------------------+
    | Shape  |                     Theseus                      |       Megatron       |
    +--------+---------+--------------+---------+---------------+---------+------------+
    | Tokens |    Flex | Flex + graph |   cuDNN | cuDNN + graph |      TE | TE + graph |
    +--------+---------+--------------+---------+---------------+---------+------------+
    |  1,024 |    16.1 |         16.1 |    24.1 |          24.1 |    24.1 |       24.1 |
    |  4,096 |    64.5 |         64.5 |    96.5 |          96.5 |    96.5 |       96.5 |
    |  8,192 |   129.0 |        129.0 |   193.0 |         193.0 |   193.0 |      193.0 |
    | 16,384 |   260.0 |        260.0 |   386.0 |         386.0 |   387.0 |      387.0 |
    | 32,768 |   520.0 |        520.0 |   772.0 |         772.0 |   772.0 |      772.0 |
    +--------+---------+--------------+---------+---------------+---------+------------+

## Desktop Blackwells

One RTX PRO 6000 Blackwell, BF16, causal attention.
Batch size 1, 16 heads, 128 features per head. No padding or dropout.
We start with Q, K and V and time both forward and backward.
These timings exclude the projections.
Both implementations selected cuDNN.

Median time (ms, lower is better)
Each of three runs measured 21 steps after warmup.
We report the median of the three medians.

    +--------+-------------------------+-----------------------+
    |        |         Theseus         |       Megatron        |
    | Tokens +---------+---------------+---------+-------------+
    |        |   cuDNN | cuDNN + graph |      TE |  TE + graph |
    +--------+---------+---------------+---------+-------------+
    |  1,024 |   0.281 |         0.317 |   0.521 |       0.149 |
    |  4,096 |   1.261 |         1.407 |   1.373 |       1.126 |
    |  8,192 |   4.256 |         4.330 |   4.053 |       3.617 |
    | 16,384 |  13.459 |        13.539 |  13.296 |      13.052 |
    +--------+---------+---------------+---------+-------------+

Our timing loop held onto the previous JAX outputs during each call.
Releasing them first let XLA reuse the buffers. At 1,024 tokens,
replay then took 0.266 ms instead of 0.317 ms.

Peak GPU memory above Q, K, V and the incoming gradient (MiB, lower is better)
We measured one call, including the output and gradients for Q, K and V.
For TE + graph, we measured memory during capture.

    +--------+-------------------------+-----------------------+
    |        |         Theseus         |       Megatron        |
    | Tokens +---------+---------------+---------+-------------+
    |        |   cuDNN | cuDNN + graph |      TE |  TE + graph |
    +--------+---------+---------------+---------+-------------+
    |  1,024 |    48.0 |          48.0 |    32.1 |        32.1 |
    |  4,096 |   192.0 |         192.0 |   128.5 |       128.5 |
    |  8,192 |   384.0 |         384.0 |   257.0 |       257.0 |
    | 16,384 |   514.0 |         514.0 |   515.0 |       515.0 |
    +--------+---------+---------------+---------+-------------+

These runs disabled JAX memory preallocation. With preallocation enabled,
JAX used 32.1, 128.5, 257.0 and 514.0 MiB above the inputs.

## Sliding windows

BF16, batch size 1, 16 query heads, 128 features per head. The window
includes the current key. KV counts key/value heads. Padded rows use
240 leading padding tokens.
Median forward and backward time in ms over 21 runs after warmup,
excluding projections. Auto names the selected kernel. A dash means
unmeasured. Flex requires a multiple of 128 tokens, which rules out 4,000.

    +--------------+--------+--------+----+-----+--------+-------+-------+-------+
    | GPU          | Tokens | Window | KV | Pad |    XLA | cuDNN |  Flex | Auto  |
    +--------------+--------+--------+----+-----+--------+-------+-------+-------+
    | H100 NVL     |  4,000 |    128 | 16 |  no |  4.340 | 0.463 |     - | cuDNN |
    |              |  4,096 |    128 | 16 |  no |      - | 0.318 | 0.255 | Flex  |
    |              |  4,096 |    128 | 16 | yes |      - | 1.459 | 0.326 | Flex  |
    |              |  4,096 |    128 |  4 |  no |      - | 0.335 | 0.256 | Flex  |
    |              |  4,096 |  1,024 | 16 |  no |      - | 0.538 | 0.519 | Flex  |
    |              |  8,192 |    128 | 16 |  no |      - | 0.472 | 0.354 | Flex  |
    +--------------+--------+--------+----+-----+--------+-------+-------+-------+
    | RTX PRO 6000 |  4,096 |    128 | 16 |  no |  6.888 | 0.520 | 0.359 | Flex  |
    | Blackwell    |  4,096 |    128 | 16 | yes |  6.876 | 1.913 | 0.358 | Flex  |
    |              |  4,096 |    128 |  4 |  no |  8.188 | 0.509 | 0.358 | Flex  |
    |              |  4,096 |  1,024 | 16 |  no |  6.856 | 0.869 | 0.890 | cuDNN |
    |              |  8,192 |    128 | 16 |  no | 25.848 | 0.889 | 0.660 | Flex  |
    +--------------+--------+--------+----+-----+--------+-------+-------+-------+
"""  # fmt: skip

import os
from contextlib import nullcontext

import jax

from theseus.config import configure, current_config
from theseus.model.utils import chip, using_chip
from .backend import (
    BaseAttentionBackend,
    Builtin,
    FlexAttention,
    JaxHopper,
    JaxTPU,
    Tlex,
)
from .backend.base import Inputs
from .mask import Causal, CausalWindow, Mask


def dwim(inputs: Inputs, backend: str | BaseAttentionBackend = "auto") -> jax.Array:
    """Choose a backend and run attention on this device.

    Build inputs with `Inputs.new(q, k, v, ...)`.
    Use `Core` to split examples and heads across devices.

    Args:
        inputs: Queries, keys, values, masks and optional score changes.
        backend: A backend instance or name. Choose `auto`, `reference`,
            `builtin`, `xla`, `cudnn`, `flex`, `tlex`, `jax_hopper`,
            `jax_tpu` or `pallas`. Only `auto` reads
            `THESEUS_ATTN_BACKEND`. Unsupported named kernels log a
            warning and use a compatible backend.

    Returns:
        Values shaped [batch, queries, query heads, value width].

    Raises:
        RuntimeError: A backend instance requires a different chip.
        ValueError: Unknown backend name or unsupported inputs for an instance.
    """
    if isinstance(backend, BaseAttentionBackend):
        with chip(*backend.CHIPS) if backend.CHIPS else nullcontext():
            if not backend.supports(inputs):
                raise ValueError(
                    f"{type(backend).__name__} does not support {inputs.dtype} "
                    f"Q/K/V shapes {inputs.q.shape}, {inputs.k.shape}, {inputs.v.shape} "
                    f"with {type(inputs.mask).__name__}"
                )
            return backend.compute(inputs)

    pure_jax = os.environ.get("THESEUS_PURE_JAX") == "1"
    requested = backend.lower()
    if requested == "auto":
        requested = os.environ.get("THESEUS_ATTN_BACKEND", "auto").lower()
    if requested == "auto" and inputs.q.shape[-1] != inputs.v.shape[-1]:
        requested = "reference"
    mask = inputs.mask
    if requested == "auto" and not pure_jax and isinstance(mask, Mask):
        if using_chip(*FlexAttention.CHIPS) and FlexAttention.supports(inputs):
            # A mask subclass can change which keys are visible. Only exact
            # built-ins match cuDNN. Check padding without reading the array.
            cudnn_masks = (
                (Mask, Causal) if using_chip(*FlexAttention.TCGEN05_CHIPS) else (Mask,)
            )
            if (
                inputs.padding_mask is None
                and inputs.modification is None
                and type(mask) in cudnn_masks
            ):
                return Builtin(parent=None).compute(inputs)

            flex = (
                configure(FlexAttention, parent=None)
                if current_config() is not None
                else FlexAttention(parent=None)
            )
            # Each KV head owns its gradients, even when many query heads
            # share it. Count its query-key pairs once on this device.
            batch, length, kv_heads, width = inputs.k.shape
            kv_tokens = batch * kv_heads * length
            large_modifier = (
                inputs.modification is not None
                and kv_tokens >= flex.auto_triton_min_kv_tokens
                and kv_tokens * length >= flex.auto_triton_min_kv_pairs
            )
            # On Ada, Flex avoids the dense padding bias. Short grouped
            # calls have too few independent KV tiles to beat cuDNN.
            padded_causal = (
                type(mask) is Causal
                and inputs.padding_mask is not None
                and inputs.modification is None
                and using_chip("ada6000", "l40", "l40s")
                and (
                    inputs.q.shape[2] == kv_heads
                    or length >= (2048 if width == 64 else 4096)
                )
            )
            narrow_window = (
                type(mask) is CausalWindow
                and mask.window <= 128
                and inputs.modification is None
                and using_chip("b6000")
            )
            if (
                using_chip(*flex.MOSAIC_CHIPS)
                or large_modifier
                or padded_causal
                or narrow_window
            ):
                return flex.compute(inputs)
        elif using_chip(*JaxTPU.CHIPS):
            use_tlex = using_chip(*Tlex.CHIPS)
            backend_type = Tlex if use_tlex else JaxTPU
            if not backend_type.supports(inputs):
                return Builtin(parent=None).compute(inputs)
            splash = (
                configure(backend_type, parent=None)
                if current_config() is not None
                else backend_type(parent=None)
            )
            length = inputs.q.shape[1]
            sizes = splash.block_sizes(length, mask)
            if sizes is None:
                return Builtin(parent=None).compute(inputs)
            dense_min = (
                splash.DEFAULT_DENSE_MIN_TOKENS
                if splash.auto_dense_min_tokens == "auto"
                else int(splash.auto_dense_min_tokens)
            )
            if inputs.modification is not None:
                # Splash handles Softcap directly. Tlex needs enough work
                # per head to pay for a separate score program.
                if length >= dense_min or JaxTPU.supports(inputs):
                    return splash.compute(inputs)
            if type(mask) is CausalWindow:
                # A larger load should not widen the windows selected by auto.
                width = min(sizes.block_kv, splash.auto_window_max_width)
                if length >= splash.auto_window_min_tokens and mask.window <= width:
                    return splash.compute(inputs)
            elif length >= dense_min and (
                not use_tlex or sizes.block_kv > splash.DEFAULT_BLOCK_SIZE
            ):
                return splash.compute(inputs)
    if requested == "reference":
        return BaseAttentionBackend(parent=None).compute(inputs)
    if requested in ("auto", "builtin"):
        return Builtin(parent=None).compute(inputs)
    if requested == "xla":
        return Builtin(parent=None, preferred_implementation="xla").compute(inputs)
    if requested == "cudnn":
        return Builtin(parent=None, preferred_implementation="cudnn").compute(inputs)
    candidates: tuple[type[Builtin], ...]
    if requested == "pallas":
        candidates = (JaxTPU, JaxHopper)
    elif requested == "jax_tpu":
        candidates = (JaxTPU,)
    elif requested == "jax_hopper":
        candidates = (JaxHopper,)
    elif requested == "flex":
        candidates = (FlexAttention,)
    elif requested == "tlex":
        candidates = (Tlex,)
    else:
        raise ValueError(f"Unknown attention backend {requested!r}")

    candidate = next((cls for cls in candidates if using_chip(*cls.CHIPS)), None)
    if pure_jax:
        BaseAttentionBackend.warn_fallback(
            requested, "THESEUS_PURE_JAX=1 disables Pallas kernels"
        )
    elif candidate is None:
        BaseAttentionBackend.warn_fallback(
            requested, "this kernel does not support the current chip"
        )
    elif not candidate.supports(inputs):
        BaseAttentionBackend.warn_fallback(
            requested,
            f"unsupported {inputs.dtype} attention with {type(inputs.mask).__name__}, "
            f"lengths {inputs.q.shape[1]}/{inputs.k.shape[1]} and head widths "
            f"{inputs.q.shape[-1]}/{inputs.v.shape[-1]}",
        )
    else:
        kernel = (
            configure(candidate, parent=None)
            if current_config() is not None
            else candidate(parent=None)
        )
        return kernel.compute(inputs)
    return Builtin(parent=None).compute(inputs)
