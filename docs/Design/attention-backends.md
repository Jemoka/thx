# Attention backends

???+ warning "Coming Soon"
    Heyoooo so I ran out of time writing docs as I have to do actual machine learning. I'll eventually catch this up but as of right now here's my friend `gpt-6-astra` who will do the talking.

---

An [attention layer](../How-to/adding/extending/attention/index.md) turns
tokens into queries, keys and values. The **backend** compares each query
with the keys it can read. It uses the scores to mix the values.

Start with `auto`. Theseus checks the chip, data type, shape and mask
when JAX traces the call. Each device handles its own examples and heads.

These settings apply to dot-product attention.
For example, Qwen 3.5 uses them in full attention layers.
Its linear layers use the gated delta rule directly.

## Which backend ran?

Look for this line in the log.

```text
ATTENTION | selected backend flex
```

The name identifies the implementation that ran.
A run can use several backends. For example, the prompt may use
`flex` and the next token may use `xla` with cached keys.

| On this chip | `auto` tries first | What fits |
|---|---|---|
| H100, H200, GH200 | `cudnn` | Full attention without padding or score modifiers |
| H100, H200, GH200 | `flex` | Causal, windowed or custom masks, padding or score modifiers |
| B100, B200, B300 | `cudnn` | Full or causal attention without padding or score modifiers |
| B100, B200, B300 | `flex` | Windowed or custom masks, padding or score modifiers |
| RTX 5090 and Ampere | `cudnn` | Full, causal or windowed attention, including left padding |
| RTX PRO 6000 Blackwell | `flex` | Causal windows up to 128 keys without score modifiers, including left padding |
| Ada, GB10 and RTX PRO 6000 Blackwell | `flex` | Large self-attention calls with score modifiers |
| Ada, GB10 and RTX PRO 6000 Blackwell | `cudnn` | Other full, causal or windowed attention, including left padding |
| TPU v6e | `tlex` | Full, causal or windows up to 128 keys from 2,048 tokens |
| TPU v6e | `tlex` | Custom score modifiers at 2,048 tokens |
| TPU v4, v5e, v5p | `jax_tpu` | Full or causal attention, including left padding |
| TPU v4, v5e, v5p | `jax_tpu` | Causal windows up to 128 keys from 2,048 tokens |
| CPU | `xla` | General attention |

When a specialized kernel cannot handle a call, `builtin` tries
cuDNN on supported GPUs and XLA elsewhere. A dense boolean mask
uses XLA. Different query and value widths use `reference`.

## What changes between backends?

**FlexAttention** (`flex`) keeps one block of queries on the GPU.
It fetches keys and values in blocks called **tiles**. The mask
tells Flex which tiles it can skip. For example, causal attention
never reads a tile containing only future keys.

```text
                  time  ──────────────────────────────────────►
queries           [               one query tile              ]
buffer A          [ load K₀,V₀ ][ use K₀,V₀ ][ load K₂,V₂ ]…
buffer B                        [ load K₁,V₁ ][ use K₁,V₁  ]…
```

Flex updates the softmax as each tile arrives. It keeps a running
maximum, sum and weighted value for each query. It can then reuse
the buffer without saving a full table of scores.
Flex accepts BF16 and FP16 self-attention with 64 or 128 features
per head and a sequence length divisible by 128.
On B100, B200 and B300, Flex uses TCGen05 instructions to multiply tiles.
It starts the next query-key product during softmax. With BF16,
it rescales a row only when a weight would exceed 256.
GB10 and RTX Blackwell lack those instructions.

On B200, cuDNN ran faster for plain full and causal attention.
Flex was faster with left padding or ALiBi.

For an unpadded batch, omit `padding_mask`. Even an all-True array
counts as padding for backend selection. This lets JAX choose a
kernel while tracing, without reading the array on every layer.

On Ada, GB10 and RTX PRO 6000 Blackwell, Flex uses Triton.
Set `backend="flex"` to use it with or without a score modifier.
Each key head accumulates gradients from all its query heads.
With few key heads, a short sequence can leave the GPU idle.

For ordinary causal attention with a padding mask, `auto` uses Triton
on L40, L40S and RTX 6000 Ada when each query head has its own key head.
When query heads share keys, the minimum length is 2,048 tokens at width
64 and 4,096 at width 128. These thresholds come from L40 measurements.
Omitting the mask keeps ordinary causal attention on cuDNN.

For modified scores, `auto` selects Triton when the device meets both limits.

```text
batch × key heads × sequence length   ≥      8,192
batch × key heads × sequence length²  ≥ 16,777,216
```

For example, one sequence of 2,048 tokens with four key heads
meets both thresholds. Under `architecture.attention.kernel.flex`,
set `auto_triton_min_kv_tokens` and `auto_triton_min_kv_pairs` to adjust them.
With Triton, `backward_tile` sets the width of a square gradient tile.
By default backward uses 64 queries and 64 keys. Forward pairs
128 queries with 32 keys to reuse each key across more queries.
If two query tiles do not fit evenly, forward keeps one.
If the selected tiles exceed the shared memory budget, Theseus
logs a warning and restores the default width and stage count.

For causal masks, Triton starts the longest rows first.
By default, it starts each row across all examples and heads.
If many heads compete for L2, nearby tiles of one head run together
to reuse the same keys. Forward can still interleave heads within
one example if they fit. Backward also reads gradients and keeps
those neighboring tiles together.

Triton uses each device’s local batch, head count and visible window.
It needs the chip’s L2 size and streaming multiprocessor count to
change the order.

**Splash** (`jax_tpu`) is JAX’s tiled TPU implementation.
It skips blocks hidden by the mask. Theseus uses Splash for BF16
self-attention with 128 or 256 features per head. All three inputs
need the same width. The sequence length must be a multiple of 128.
With 64 features and ordinary scores, `auto` picks XLA.
Requesting Splash explicitly logs the reason for switching to XLA.

**Tlex** (`tlex`) runs on TPU v6e. With default settings, it has
a fast path for unpadded causal BF16 attention at 2,048 tokens.
Use 128 features per head and equal query and key head counts.
Each program handles one head. It reads 256 queries at a time,
skips future keys and starts the next product during softmax.
Backward uses one saved log sum per query to recover probabilities.

For other ordinary calls, Tlex tunes Splash. It can reuse the same
probabilities for all three gradients. Choose `backward: fused` to
use this Splash pass even when the causal kernel fits.

Splash supports `Softcap` directly. For [other score modifiers](../How-to/adding/extending/attention/modifier.md),
Tlex keeps one head's keys and values in TPU vector memory.
It reads a block of queries, changes the scores and applies softmax.
Backward recomputes each block and updates all three gradients.
Neither pass saves a full table of scores.
Modifiers requesting FP16 activations use XLA on v6e.

See [tile sizes and gradient settings](../How-to/adding/extending/attention/dwim.md).

**JAX Mosaic attention** (`jax_hopper`) runs on Hopper. Use it for
unmasked FP16 self-attention without padding. `pallas` requests this
kernel on Hopper or Splash on TPU.
JAX uses `batch`, `heads`, `q_seq`, `kv_seq` and `wg` inside this kernel.
If a device mesh uses one of those names, Theseus warns and runs
built-in attention. Flex works with the default `batch` and `shard` axes.

**Built-in attention** (`builtin`) calls JAX’s
[dot product attention](https://docs.jax.dev/en/latest/_autosummary/jax.nn.dot_product_attention.html).
`cudnn` requests NVIDIA’s implementation. `xla` requests JAX’s portable
implementation. XLA can be faster on short sequences. cuDNN typically
uses less temporary memory on long sequences.

For equal-length queries and keys without a cache offset, cuDNN can apply
`CausalWindow` directly. The window includes the current key. Built-in
attention keeps one-token windows on XLA for exact zero query and key
gradients. Windows with score modifiers also stay on XLA so that ALiBi
biases retain FP32 precision. Passing padding flags to cuDNN adds a dense
bias, even when all flags are true.

For FP16, XLA uses the dense operations in `reference` on CPU and
when Q or K is a single vector per KV head. This includes decoding
one token with ordinary multi-head attention. Grouped attention can
still use JAX dot product attention for multiple queries per KV head.

**Reference attention** (`reference`) builds the full score table.
Use it to check small examples. Doubling the sequence length
quadruples the number of scores.

## How do I choose one?

Set `architecture.attention.backend` in your model configuration.
This example chooses Flex and its Mosaic backward pass.

```yaml
architecture:
  attention:
    backend: flex
    kernel:
      flex:
        backward: mosaic
```

`backend` selects the implementation. `kernel.flex` only tunes Flex.
For one device, build `Inputs` and call `dwim()`.
[Core](../How-to/adding/extending/attention/core.md) handles multiple devices.

```python
import jax.numpy as jnp
from theseus.model.attention import dwim
from theseus.model.attention.backend.base import Inputs
from theseus.model.attention.mask import Causal

# One example, 128 tokens, four heads, 64 features per head.
q = k = v = jnp.ones((1, 128, 4, 64), dtype=jnp.bfloat16)
inputs = Inputs.new(q, k, v, mask=Causal())
output = dwim(inputs)
```

To compare runs, leave the setting on `auto`.
Set `THESEUS_ATTN_BACKEND=xla` for one run.
An explicit backend name takes precedence over this variable.
`THESEUS_PURE_JAX=1` disables Pallas kernels selected by name.
If a request cannot run, check the fallback warning.

To add an implementation, [extend a backend](../How-to/adding/extending/attention/backend.md).

## Kernel settings

Set these fields under `architecture/attention/kernel`.
Leave them on their defaults when adding a backend.

| Field | What it controls |
|---|---|
| `jax_tpu/auto_dense_min_tokens` | Shortest full or causal sequence for automatic selection |
| `jax_tpu/auto_window_min_tokens` | Shortest sequence for a window |
| `jax_tpu/auto_window_max_width` | Widest window, limited to one key tile |
| `tlex/backward` | `auto`, `separate` or `fused` |
| `flex/backward` | `auto`, `mosaic` or `triton` |

On TPU v6e, `separate` computes the query gradient separately.
`fused` computes all three gradients together.
Setting `block_q_dq` or `block_kv_dq` requires the separate pass.
With `auto`, the causal kernel runs when supported.
Otherwise, Splash can fuse gradients for full or causal attention
at 1,024, 2,048 and 4,096 tokens. Windows use separate passes.

For [custom modifiers](../How-to/adding/extending/attention/modifier.md) on v6e, use scalar weights.
Set `block_q` and `block_q_dkv` to 128 or 256.
Both must divide the sequence length. Leave key sizes on `auto`.

On Hopper and server Blackwell, Flex defaults to Mosaic.
Setting a Triton option selects Triton in `auto`.
Under `flex`, the defaults are `backward_tile=64`, `num_warps=4`
and `num_stages=2`.
