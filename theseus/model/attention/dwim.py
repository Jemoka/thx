"""Dispatch a fast attention kernel.

# Configuration
dwim chooses a kernel to run attention. There's a backend="[blah]"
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

# Implementations available

Pass the quoted string as `backend`. When several kernels share a name,
the device, inputs and kernel settings determine which one runs.

- `Auto` ("auto") - Choose a backend using the chart below.
- `Reference` / `Dense JAX` ("reference") - Compute the full QK^T matrix in JAX.
- `Builtin` ("builtin") - Choose cuDNN, XLA or dense JAX as shown in section 4.
- `XLA` ("xla") - Request JAX's portable dot product attention.
- `cuDNN` ("cudnn") - Request NVIDIA's fused attention kernel.
- `Flex (FA)` ("flex") - Run Tri Dao's FlashAttention 4 kernels through CuTe.
- `Flex (Mosaic)` ("flex") - Run Mosaic GPU kernels on Hopper, B100, B200 or B300.
- `Flex (Triton)` ("flex") - Run Triton kernels on Ampere, Ada, RTX Blackwell or GB10.
- `Splash` ("jax_tpu") - Run JAX's blockwise attention on TPU.
- `JAX Mosaic` ("jax_hopper") - Run JAX's full FP16 attention on Hopper.
- `Pallas` ("pallas") - Request Splash on TPU or JAX Mosaic on Hopper.
- `Tlex (causal)` ("tlex") - Skip future keys on TPU v6e.
- `Tlex (scores)` ("tlex") - Apply custom score modifiers on TPU v6e.
- `FA` / `FlashAttention 4` ("fa4") - Run FlashAttention directly for full,
  causal or sliding-window self-attention. Auto never selects this backend
  directly because Flex can run the same kernels and also handles custom
  masks, padding and score modifiers.

# So what does auto do?
Its time to play 2026's hit Family Friendly Christmas game:
"which kernel runs under what conditions?"

The chart assumes default settings. Section 2d covers calls where Flex
uses different kernels for forward and backward.

## Annotations
Q, K and V are queries, keys and values.
Each has shape [batch, tokens, heads, features per head].
T counts query tokens. D counts features per query head.
mask selects query-key pairs. padding_mask marks real key tokens.

## The Game
Start at 1. Read each section from top to bottom.
Follow the first box with any matching line. Indented lines give
alternatives for the condition above them. The right box names the kernel.

### 1. Start here

```text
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
```

### 2. GPU

W is the width of a CausalWindow, including the current key. Only the
exact Mask, Causal and CausalWindow types are built in. Other mask
classes count as custom.

Plain means no padding mask and no score modifier. Direct `backend="fa4"`
accepts plain built-in masks. Flex (FA) can also supply FlashAttention
with custom masks and padding. Even an all-True array counts as padding.
Score modifiers such as ALiBi use native Flex or a compatible Builtin
implementation. ALiBi subtracts a distance penalty from each score.

The boxes name the forward kernel. If FlashAttention is unavailable or
the tile sizes do not divide T, Flex uses Mosaic in 2a and Triton in 2b.

In 2a and 2b, Flex (FA) handles custom masks in two ways.

- **Interleaved groups.** Group tokens by their position modulo G, where
  G is 2, 4, 8, 16, 32 or 64 and each group has a multiple of 128 tokens.
  On each head, query groups pair one-to-one with key groups. For example,
  a checkerboard can pair even queries with even keys and odd queries
  with odd keys. Each group runs full attention with its own padding.
- **Tile lists.** Skip empty tiles, use every score in full tiles and
  check individual pairs in partial tiles. Windows need only two bounds.
  Other predicates use one bit per pair in each partial tile. Flex uses
  its native kernel if the structural mask averages over eight partial
  tiles per query tile or would need over 16 MiB before deduplication.

Padding is a separate input. On each call Flex removes tiles with no
real keys and moves full tiles with holes into the partial list. For
example, hiding key 9 makes a full tile containing keys 0–63 partial.
Changing the padding flags does not require a new compiled program.

```text
+-------------------------------------------------+
| dtype is neither FP16 nor BF16                  |
| D outside {64, 128}                             |------> Go to 4 (Builtin)
| any modifier parameter is not scalar            |
+-------------------------------------------------+
| H100, H200 or GH200 (Hopper)                    |------> Go to 2a
| B100, B200 or B300                              |
+-------------------------------------------------+
| L40, L40S or RTX 6000 Ada (Ada)                 |------> Go to 2b
| RTX PRO 6000 Blackwell (RTX Blackwell)          |
+-------------------------------------------------+
| GB10                                            |------> Go to 2c
+-------------------------------------------------+
| otherwise                                       |------> Go to 4 (Builtin)
+-------------------------------------------------+
```

### 2a. Hopper and B100/B200/B300

```text
+-------------------------------------------------+        +--------------------+
| W = 1 without a modifier                        |------> | Return V unchanged |
+-------------------------------------------------+        +--------------------+
| custom mask with groups or lists, no modifier   |------> |     Flex (FA)      |
+-------------------------------------------------+        +--------------------+
| modifier present                                |        |                    |
| Hopper with W <= 128 and W < T                  |------> |   Flex (Mosaic)    |
| any other custom mask                           |        |                    |
+-------------------------------------------------+        +--------------------+
| otherwise                                       |------> |     Flex (FA)      |
+-------------------------------------------------+        +--------------------+
```

### 2b. Ada and RTX Blackwell

```text
+-------------------------------------------------+
| modifier present                                |------> Go to 2c
+-------------------------------------------------+
| plain Mask() or Causal() at or above the        |------> Go to 4 (Builtin)
| corresponding length in the table below         |
+-------------------------------------------------+        +--------------------+
| W = 1                                           |------> | Return V unchanged |
+-------------------------------------------------+        +--------------------+
| custom mask with groups or lists                |------> |     Flex (FA)      |
+-------------------------------------------------+        +--------------------+
| any other custom mask                           |------> |   Flex (Triton)    |
| Ada with D = 64 and W <= 64                     |        |                    |
+-------------------------------------------------+        +--------------------+
| otherwise                                       |------> |     Flex (FA)      |
+-------------------------------------------------+        +--------------------+
```

The measurements below give the reason for each cuDNN exception.
A dash means Flex handles every supported length.

    GPU             Mask          D = 64   D = 128
    Ada             Mask()        12,288     4,096
    Ada             Causal()      16,384    10,240
    RTX Blackwell   Mask()             -    16,384
    RTX Blackwell   Causal()           -         -

With a one-key window, the only visible value has weight one. Each
query head gets its key head's V. A padded key gives zero instead.

### 2c. Check the modifier

N counts keys per device. N = batch size * K heads * T.

```text
+-------------------------------------------------+
| no modifier                                     |
| N < 8192                                        |------> Go to 4 (Builtin)
| N * T < 16777216                                |
+-------------------------------------------------+        +------------------+
| otherwise                                       |------> |  Flex (Triton)   |
+-------------------------------------------------+        +------------------+
```

### 2d. Which Flex kernel computes the gradients?

Flex (Mosaic) and Flex (Triton) keep the same backend for both passes.
After Flex (FA), backward also uses FlashAttention unless one of the
rules below calls for native gradients. Native gradients use Flex (Mosaic)
on Hopper, B100, B200 and B300, or Flex (Triton) on Ada and RTX Blackwell.

- On B100, B200 and B300, plain full and causal attention use Flex (FA)
  for both passes. Windows shorter than the sequence and sparse tiles
  use Flex (Mosaic) for gradients.
- For sparse tiles, use native gradients if the reverse traversal cannot
  represent the mask or averages at most 512 query tokens per key tile.
  Padded full and causal attention can use short runs too.
- A window covering the sequence becomes causal. For shorter windows,
  use native gradients up to the widths below. R is the number of query
  rows on this device, batch size * Q heads * T.

```text
GPU or condition (first match)             D = 64    D = 128
Hopper or R >= 131072                         256        256
RTX Blackwell                                 128         64
Ada with R >= 65536                            64        128
Ada with R < 65536                             64          0
```

### 3. TPU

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

```text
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
```

### 4. Builtin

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

```text
+-------------------------------------------------+        +------------------+
| modifier present and not ALiBi                  |------> |    Dense JAX     |
+-------------------------------------------------+        +------------------+
| all cuDNN conditions hold                       |------> |      cuDNN       |
+-------------------------------------------------+        +------------------+
| FP16 on CPU or with a vector                    |------> |    Dense JAX     |
+-------------------------------------------------+        +------------------+
| otherwise                                       |------> |       XLA        |
+-------------------------------------------------+        +------------------+
```

# GPU measurements

One BF16 sequence, 16 query heads, 128 features per head, no dropout.
Each step starts with Q, K, V and the incoming gradient. We time the
forward pass and all three gradients together, excluding projections.
Times are medians of 21 synchronized calls after warmup, in milliseconds.
We disabled JAX memory preallocation and checked for other GPU jobs.

We reran Flex with JAX 0.10.2 and CUTLASS DSL 4.9.0. The H100 and RTX
comparison tables retain the earlier cuDNN, XLA and Megatron measurements.
The H100 hit its power limit on the longest sequences. Small differences
between runs can come from clock speeds or launch overhead.

## Causal attention

16 key/value heads, no padding. We forced each backend separately.
Flex (FA) uses FlashAttention in both passes. FA + graph and cuDNN + graph
use XLA's CUDA graph replay. We checked replay at 4,096 tokens with
Nsight Systems. TE is Megatron Core 0.16.1 with Transformer Engine 2.22.0.
TE + graph replays both passes in PyTorch with fixed buffers.

Peak memory in MiB includes the output, gradients and scratch space above
the four inputs for one call. TE + graph includes capture. The timing
loop keeps the previous JAX outputs alive until the next call returns.

### H100 NVL

Auto selects Flex (FA) at every length shown. One run of 21 steps.

Time (ms)

    +--------+-------------------------------------------------+---------------------+
    | Shape  |                     Theseus                     |      Megatron       |
    +--------+-----------+------------+--------+---------------+--------+------------+
    | Tokens | Flex (FA) | FA + graph |  cuDNN | cuDNN + graph |     TE | TE + graph |
    +--------+-----------+------------+--------+---------------+--------+------------+
    |  1,024 |     0.214 |      0.191 |  0.250 |         0.266 |  1.078 |      0.107 |
    |  4,096 |     0.692 |      0.685 |  0.891 |         0.898 |  0.982 |      0.729 |
    |  8,192 |     2.272 |      2.356 |  2.787 |         2.737 |  2.714 |      2.556 |
    | 16,384 |     8.669 |      8.650 |  9.566 |         9.597 |  9.226 |      9.301 |
    | 32,768 |    34.984 |     35.268 | 36.954 |        36.997 | 37.207 |     38.443 |
    +--------+-----------+------------+--------+---------------+--------+------------+

Peak memory (MiB)

    +--------+------------------------------------------------+--------------------+
    | Shape  |                    Theseus                     |      Megatron      |
    +--------+-----------+------------+-------+---------------+-------+------------+
    | Tokens | Flex (FA) | FA + graph | cuDNN | cuDNN + graph |    TE | TE + graph |
    +--------+-----------+------------+-------+---------------+-------+------------+
    |  1,024 |      24.2 |       24.2 |  24.1 |          24.1 |  24.1 |       24.1 |
    |  4,096 |      96.8 |       96.8 |  96.5 |          96.5 |  96.5 |       96.5 |
    |  8,192 |     193.5 |      193.5 | 193.0 |         193.0 | 193.0 |      193.0 |
    | 16,384 |     387.0 |      387.0 | 386.0 |         386.0 | 387.0 |      387.0 |
    | 32,768 |     774.0 |      774.0 | 772.0 |         772.0 | 772.0 |      772.0 |
    +--------+-----------+------------+-------+---------------+-------+------------+

### RTX PRO 6000 Blackwell

Auto selects Flex (FA) at every length shown. Median of three runs.
In the earlier cuDNN test at 1,024 tokens, releasing the previous output
before replay reduced the time from 0.317 to 0.266 ms.

Time (ms)

    +--------+-------------------------------------------------+---------------------+
    | Shape  |                     Theseus                     |      Megatron       |
    +--------+-----------+------------+--------+---------------+--------+------------+
    | Tokens | Flex (FA) | FA + graph |  cuDNN | cuDNN + graph |     TE | TE + graph |
    +--------+-----------+------------+--------+---------------+--------+------------+
    |  1,024 |     0.239 |      0.249 |  0.281 |         0.317 |  0.521 |      0.149 |
    |  4,096 |     1.112 |      1.122 |  1.261 |         1.407 |  1.373 |      1.126 |
    |  8,192 |     3.663 |      3.687 |  4.256 |         4.330 |  4.053 |      3.617 |
    | 16,384 |    13.037 |     13.115 | 13.459 |        13.539 | 13.296 |     13.052 |
    +--------+-----------+------------+--------+---------------+--------+------------+

Peak memory (MiB)

    +--------+------------------------------------------------+--------------------+
    | Shape  |                    Theseus                     |      Megatron      |
    +--------+-----------+------------+-------+---------------+-------+------------+
    | Tokens | Flex (FA) | FA + graph | cuDNN | cuDNN + graph |    TE | TE + graph |
    +--------+-----------+------------+-------+---------------+-------+------------+
    |  1,024 |      24.2 |       24.2 |  48.0 |          48.0 |  32.1 |       32.1 |
    |  4,096 |      96.8 |       96.8 | 192.0 |         192.0 | 128.5 |      128.5 |
    |  8,192 |     193.5 |      193.5 | 384.0 |         384.0 | 257.0 |      257.0 |
    | 16,384 |     387.0 |      387.0 | 514.0 |         514.0 | 515.0 |      515.0 |
    +--------+-----------+------------+-------+---------------+-------+------------+

With JAX preallocation enabled, the earlier cuDNN peaks were
32.1, 128.5, 257.0 and 514.0 MiB.

### L40 (Ada)

Median of three runs. The two Flex modes had the same peak memory.

    +--------+--------------+---------------+----------+---------------+-----------+
    | Tokens | Flex (FA) ms | FA + graph ms | cuDNN ms | Flex (FA) MiB | Auto      |
    +--------+--------------+---------------+----------+---------------+-----------+
    |  1,024 |        0.316 |         0.328 |    0.383 |          24.2 | Flex (FA) |
    |  4,096 |        2.119 |         2.202 |    2.529 |          96.8 | Flex (FA) |
    |  8,192 |        7.865 |         7.878 |    8.089 |         193.5 | Flex (FA) |
    | 16,384 |       34.101 |        34.456 |   29.932 |         387.0 | cuDNN     |
    +--------+--------------+---------------+----------+---------------+-----------+

## Sliding windows

The window includes the current key. KV counts key/value heads.
Pad means 240 leading keys are hidden. A dash means unmeasured.
Flex needs a multiple of 128 tokens, which rules out 4,000.
Auto names the forward kernel. An asterisk marks Flex (FA) forward
with Flex (Triton) backward. All other rows use the same attention
kernel family in both directions.

Time (ms)

    +--------------+--------+--------+----+-----+--------+-------+-------+---------------+
    | GPU          | Tokens | Window | KV | Pad |    XLA | cuDNN |  Flex | Auto          |
    +--------------+--------+--------+----+-----+--------+-------+-------+---------------+
    | H100 NVL     |  4,000 |    128 | 16 |  no |  4.340 | 0.463 |     - | cuDNN         |
    |              |  4,096 |    128 | 16 |  no |      - | 0.318 | 0.269 | Flex (Mosaic) |
    |              |  4,096 |    128 | 16 | yes |      - | 1.459 | 0.292 | Flex (Mosaic) |
    |              |  4,096 |    128 |  4 |  no |      - | 0.335 | 0.257 | Flex (Mosaic) |
    |              |  4,096 |  1,024 | 16 |  no |      - | 0.538 | 0.465 | Flex (FA)     |
    |              |  8,192 |    128 | 16 |  no |      - | 0.472 | 0.374 | Flex (Mosaic) |
    +--------------+--------+--------+----+-----+--------+-------+-------+---------------+
    | RTX PRO 6000 |  4,096 |    128 | 16 |  no |  6.888 | 0.520 | 0.276 | Flex (FA)     |
    | Blackwell    |  4,096 |    128 | 16 | yes |  6.876 | 1.913 | 0.309 | Flex (FA)*    |
    |              |  4,096 |    128 |  4 |  no |  8.188 | 0.509 | 0.291 | Flex (FA)     |
    |              |  4,096 |  1,024 | 16 |  no |  6.856 | 0.869 | 0.620 | Flex (FA)     |
    |              |  8,192 |    128 | 16 |  no | 25.848 | 0.889 | 0.605 | Flex (FA)*    |
    +--------------+--------+--------+----+-----+--------+-------+-------+---------------+
    | L40 (Ada)    |  4,096 |    128 | 16 |  no |      - | 0.756 | 0.598 | Flex (FA)*    |
    |              |  4,096 |    128 | 16 | yes |      - | 3.432 | 0.467 | Flex (FA)*    |
    |              |  4,096 |    128 |  4 |  no |      - | 0.720 | 0.455 | Flex (FA)*    |
    |              |  4,096 |  1,024 | 16 |  no |      - | 1.403 | 1.127 | Flex (FA)     |
    |              |  8,192 |    128 | 16 |  no |      - | 1.656 | 1.083 | Flex (FA)*    |
    +--------------+--------+--------+----+-----+--------+-------+-------+---------------+

## When is cuDNN faster?

We compared Flex (FA) with cuDNN on the same GPU, alternating which ran
first. Both used the same inputs. Across the three GPUs, full attention
at 128, 512, 1,024 and 1,536 tokens ran faster with Flex in 47 of 48
cases. We tried widths 64 and 128 with 4 or 16 KV heads. The median time
reduction was 15%. The one cuDNN win was under a microsecond.

For long sequences the result depends on the mask and head width.
These pairs of samples explain each cutoff in section 2b.
Each pair gives Flex (FA) / cuDNN in ms, with 16 KV heads. The cutoffs
are estimates. Batch size, head sharing and GPU clocks can move them.

    +--------------+--------+-----+--------+---------------+--------+-----------------+
    | GPU          | Mask   |   D | Tokens |  Flex / cuDNN | Tokens |    Flex / cuDNN |
    +--------------+--------+-----+--------+---------------+--------+-----------------+
    | L40          | full   | 128 |  3,072 | 2.472 / 2.510 |  4,096 |   4.163 / 4.126 |
    | L40          | full   |  64 |  8,192 | 7.342 / 7.859 | 12,288 | 16.730 / 16.184 |
    | L40          | causal | 128 |  8,192 | 7.938 / 8.089 | 10,240 | 12.606 / 12.304 |
    | L40          | causal |  64 | 12,288 | 8.898 / 9.533 | 16,384 | 17.542 / 15.769 |
    | RTX PRO 6000 | full   | 128 |  4,096 | 2.089 / 2.093 | 16,384 | 26.441 / 25.067 |
    +--------------+--------+-----+--------+---------------+--------+-----------------+

The 8,192-token L40 causal time here comes from the paired run.
The main table timed Flex separately with and without graph replay.

Padding changes the result. With 240 leading padding tokens, full
attention at 4,096 tokens on L40 took 3.664 ms with Flex (FA) and
5.967 ms with cuDNN. A custom mask can also skip whole tiles in Flex.

Window width also matters. On H100 at 4,096 tokens and 16 KV heads,
a 128-key window took 0.255 ms with Flex (Mosaic) and 0.294 ms with
Flex (FA) in a separate comparison. At 1,024 keys the order reversed
to 0.599 ms and 0.500 ms. On L40 at 128 keys, pairing Flex (FA) forward
with Flex (Triton) backward took 0.500 ms versus 0.604 ms for two FA
passes. At 1,024 keys, two FA passes took 1.130 ms versus 1.297 ms
with Triton backward.

B100, B200 and B300 use Flex (FA) for plain full and causal attention.
We verified that auto and direct FA4 lower to identical programs on
SM100 and SM103 targets. We have no timings for those kernels yet.
The earlier B200 causal result of 2.22 ms for cuDNN versus 3.61 ms
for Flex (Mosaic) measured a different implementation.
"""  # fmt: skip

import os
from contextlib import nullcontext

import jax

from theseus.config import configure, current_config
from theseus.model.utils import chip, using_chip
from .backend import (
    BaseAttentionBackend,
    Builtin,
    FA4,
    FlexAttention,
    JaxHopper,
    JaxTPU,
    Tlex,
)
from .backend.base import Inputs
from .mask import Causal, CausalWindow, Mask


#### public functions ####


def dwim(inputs: Inputs, backend: str | BaseAttentionBackend = "auto") -> jax.Array:
    """Choose a backend and run attention on this device.

    Build inputs with `Inputs.new(q, k, v, ...)`. Use `Core` to split
    examples and heads across devices. Automatic selection considers the
    device, sequence length, head layout and mask. A backend instance
    requires that exact implementation to support the inputs.

    Args:
        inputs: Queries, keys, values, masks and optional score changes.
        backend: A backend instance or name. Choose `auto`, `reference`,
            `builtin`, `xla`, `cudnn`, `flex`, `fa4`, `tlex`, `jax_hopper`,
            `jax_tpu` or `pallas`. Only `auto` reads
            `THESEUS_ATTN_BACKEND`. Unsupported named kernels log a
            warning and use a compatible backend.

    Returns:
        Values shaped [batch, queries, query heads, value width].

    Raises:
        RuntimeError: A backend instance requires a different chip or the
            direct FlashAttention backend cannot launch on this device.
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
        if using_chip(
            *FlexAttention.MOSAIC_CHIPS, *FlexAttention.AUTO_TRITON_CHIPS
        ) and FlexAttention.supports(inputs):
            batch, length, kv_heads, width = inputs.k.shape
            ada = using_chip("ada6000", "l40", "l40s")
            rtx = using_chip("b6000")
            # Only exact built-ins match cuDNN. A subclass can change
            # visibility, and padding can change on every call.
            if inputs.padding_mask is None and inputs.modification is None:
                if ada:
                    full_min = 4096 if width == 128 else 12288
                    causal_min = 10240 if width == 128 else 16384
                    if (type(mask) is Mask and length >= full_min) or (
                        type(mask) is Causal and length >= causal_min
                    ):
                        return Builtin(parent=None).compute(inputs)
                if rtx and type(mask) is Mask and width == 128 and length >= 16384:
                    return Builtin(parent=None).compute(inputs)

            flex = (
                configure(FlexAttention, parent=None)
                if current_config() is not None
                else FlexAttention(parent=None)
            )
            # Each KV head owns its gradients, even when many query heads
            # share it. Count its query-key pairs once on this device.
            kv_tokens = batch * kv_heads * length
            large_modifier = (
                inputs.modification is not None
                and kv_tokens >= flex.auto_triton_min_kv_tokens
                and kv_tokens * length >= flex.auto_triton_min_kv_pairs
            )
            if (
                using_chip(*flex.MOSAIC_CHIPS)
                or ((ada or rtx) and inputs.modification is None)
                or large_modifier
            ):
                return flex.compute(inputs)
        elif (
            inputs.modification is not None
            and using_chip(
                *FlexAttention.MOSAIC_CHIPS, *FlexAttention.AUTO_TRITON_CHIPS
            )
            and FlexAttention.supports(inputs._replace(modification=None))
        ):
            BaseAttentionBackend.log_fallback(
                "flex",
                "a modifier parameter is not scalar",
                "dense JAX",
                note="Memory use grows quadratically with sequence length.",
            )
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
    elif requested == "fa4":
        candidates = (FA4,)
    elif requested == "flex":
        candidates = (FlexAttention,)
    elif requested == "tlex":
        candidates = (Tlex,)
    else:
        raise ValueError(f"Unknown attention backend {requested!r}")

    candidate = next((cls for cls in candidates if using_chip(*cls.CHIPS)), None)
    if pure_jax:
        BaseAttentionBackend.log_fallback(
            requested, "THESEUS_PURE_JAX=1 disables Pallas and CuTe kernels"
        )
    elif candidate is None:
        BaseAttentionBackend.log_fallback(
            requested, "this kernel does not support the current chip"
        )
    elif not candidate.supports(inputs):
        BaseAttentionBackend.log_fallback(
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
