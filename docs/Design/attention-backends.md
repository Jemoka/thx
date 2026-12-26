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
| H100, H200, GH200, B100, B200, B300 | `flex` | All supported self-attention, including full and causal |
| RTX 5090 and Ampere | `cudnn` | Full, causal or windowed attention, including left padding |
| Ada and RTX PRO 6000 Blackwell | `cudnn` | Long, unpadded sequences at the [lengths below](#when-does-cudnn-win), without score modifiers |
| Ada and RTX PRO 6000 Blackwell | `flex` | Other supported self-attention without score modifiers, including custom masks and padding |
| Ada, GB10 and RTX PRO 6000 Blackwell | `flex` | Large self-attention calls with score modifiers |
| Ada, GB10 and RTX PRO 6000 Blackwell | `cudnn` | Other full, causal or windowed attention |
| TPU v6e | `tlex` | Full, causal or windows up to 128 keys from 2,048 tokens |
| TPU v6e | `tlex` | Custom score modifiers at 2,048 tokens |
| TPU v4, v5e, v5p | `jax_tpu` | Full or causal attention, including left padding |
| TPU v4, v5e, v5p | `jax_tpu` | Causal windows up to 128 keys from 2,048 tokens |
| CPU | `xla` | General attention |

When a specialized kernel cannot handle a call, `builtin` tries
cuDNN on supported GPUs and XLA elsewhere. A dense boolean mask
uses XLA. Different query and value widths use `reference`.

## What changes between backends?

**FlashAttention 4** (`fa4`) runs Dao's fused NVIDIA kernels directly.
It accepts FP16 or BF16 self-attention with 64 or 128 features per head,
equal query and key lengths divisible by 128, and no padding, cache
offset or score modifier. Use `Mask()`, `Causal()` or `CausalWindow(...)`.
A custom subclass can change which keys a query can read, so it belongs
on the Flex path.

One CuTe call computes the scores, softmax and weighted values. During
training a second call prepares the row statistics, computes all three
gradients and converts them to the input dtype on the JAX stream.
Query heads that share a key head accumulate their key and value
gradients in extra FP32 buffers. Atomic additions can change the last
bits between runs. A one-token window simply copies each value to the
query heads that read it.

Use `backend="fa4"` or `THESEUS_ATTN_BACKEND=fa4` to request this backend.
Look for `fa4` and `fa4 backward` in the log. Flex tuning settings have
no effect on these calls. The CUDA dependency groups install NVIDIA's
DSL from wheels. The adapter imports no Torch and needs no local nvcc.
JAX compiles the kernels during worker warmup and reuses matching
specializations within the process.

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

Flex can use the same FlashAttention 4 kernels for either pass. For
custom masks, it supplies the allowed key tiles per head and query tile.
Backward transposes the traversal and visits Q tiles per KV tile.
Each row has two lists. FlashAttention reads full tiles directly and
checks individual pairs only in partial tiles. Flex stores window bounds
or packed visibility bits for these checks. It shares identical bit
patterns across tiles. If a custom mask would require more than 16 MiB
before sharing, or more than eight partial tiles per query tile on
average, Flex evaluates it directly with Mosaic or Triton.

Padding can change on every call. Flex counts real keys once per key
tile, drops empty tiles and moves tiles with holes to the partial list.
For causal attention, every key tile has a consecutive run of query
tiles in backward. The kernel computes their indices from the first
query and the visit count. It still checks individual padding bits
where needed. Score modifiers and their gradients stay in native Flex.

An interleaved mask such as `(i + j + head) % 2 == 0` touches every
ordinary tile. Flex checks whether each query group reads exactly one
key group, verifies every pair and caches that result. When this works,
it folds the groups into the head dimension, or into the batch dimension
when each group needs its own padding flags. The two half-length problems
use full attention. JAX differentiates the input and output permutations.
This applies to power-of-two periods up to 64 when each group has a
multiple of 128 tokens. Arbitrary predicates still require a quadratic
scan at trace time, in bounded chunks.

To request CuTe inside Flex for both passes, set `forward: fa4` and
`backward: fa4` under `kernel.flex`. Look for `flex (fa4)` and
`flex backward (fa4)` in the log. A pass that cannot use CuTe keeps
the native Flex implementation. Use `forward: native` and
`backward: auto` for the original implementation.

### When does cuDNN win?

On L40, H100 NVL and RTX PRO 6000 Blackwell, Flex ran full attention
faster in 47 of 48 short-sequence comparisons. For longer sequences the
result depended on head width and mask. For plain attention, `auto`
switches to cuDNN at the lengths below. A dash means it stays with Flex.
These are estimates from BF16 forward and backward timings in
[the dispatch tables](../Reference/model/attention/dwim.md).

| GPU | Mask | Width 64 | Width 128 |
|---|---|---:|---:|
| Ada | Full | 12,288 | 4,096 |
| Ada | Causal | 16,384 | 10,240 |
| RTX PRO 6000 Blackwell | Full | — | 16,384 |
| RTX PRO 6000 Blackwell | Causal | — | — |

These cutoffs apply only to the exact `Mask()` and `Causal()` types,
without padding or score modifiers. A subclass can change which keys
are visible. Use an explicit backend to override automatic selection.

### Which GPU kernels does Flex use?

The native forward and gradients use Mosaic on Hopper and datacenter
Blackwell. On B100, B200 and B300, Mosaic uses TCGen05 to multiply tiles.
It starts the next query-key product during softmax. With BF16,
it rescales a row only when a weight would exceed 256.
GB10 and RTX Blackwell lack those instructions.

On B100, B200 and B300, plain full and causal attention use the
FlashAttention kernels in both directions. We checked the compiler
output for these targets. The earlier B200 timings compared cuDNN
with native Mosaic. FlashAttention timings on B200 are still pending.

For an unpadded batch, omit `padding_mask`. Even an all-True array
counts as padding for backend selection. This lets JAX choose a
kernel while tracing, without reading the array on every layer.

On Ampere, Ada, GB10 and RTX Blackwell, native Flex uses Triton.
Set `backend="flex"` to use Flex with or without a score modifier.
Each key head accumulates gradients from all its query heads.
With few key heads, a short sequence can leave the GPU idle.

On Ada and RTX PRO 6000 Blackwell, `auto` selects Flex for padded
self-attention without score modifiers. The device checks the padding
array, including any holes in the middle of a sequence.

For modified scores, `auto` selects Triton when the device meets both limits.

```text
batch × key heads × sequence length   ≥      8,192
batch × key heads × sequence length²  ≥ 16,777,216
```

For example, one sequence of 2,048 tokens with four key heads
meets both thresholds. Under `architecture.attention.kernel.flex`,
set `auto_triton_min_kv_tokens` and `auto_triton_min_kv_pairs` to adjust them.
With Triton, `backward_tile` sets the width of a square gradient tile.
By default backward uses 64 queries and 64 keys. Triton forward pairs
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

### Other backends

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

On a supported NVIDIA worker, pass an instance to require the direct
kernel. The instance checks the device and input layout and raises an
error for unsupported calls. As with other backends, the string name
warns and selects `builtin` for unsupported devices or inputs.

```python
from theseus.model.attention.backend import FA4, FlexAttention

direct = FA4()(q, k, v, mask=Causal())
named = dwim(inputs, backend="fa4")
flex = FlexAttention(forward="fa4", backward="fa4")
with_fallback = flex(q, k, v, mask=Causal())
```

`FA4.supports(inputs)` checks only input metadata. The dispatcher checks
the chip separately. A direct call needs a matching GPU and the CUTLASS
DSL wheel at trace time. Use `flex` for native GPU fallbacks.

To compare runs, leave the setting on `auto`.
Set `THESEUS_ATTN_BACKEND=xla` for one run.
An explicit backend name takes precedence over this variable.
`THESEUS_PURE_JAX=1` disables named Pallas and CuTe kernels.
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
| `flex/forward` | `auto`, `fa4` or `native` |
| `flex/backward` | `auto`, `fa4`, `mosaic` or `triton` |

On TPU v6e, `separate` computes the query gradient separately.
`fused` computes all three gradients together.
Setting `block_q_dq` or `block_kv_dq` requires the separate pass.
With `auto`, the causal kernel runs when supported.
Otherwise, Splash can fuse gradients for full or causal attention
at 1,024, 2,048 and 4,096 tokens. Windows use separate passes.

For [custom modifiers](../How-to/adding/extending/attention/modifier.md) on v6e, use scalar weights.
Set `block_q` and `block_q_dkv` to 128 or 256.
Both must divide the sequence length. Leave key sizes on `auto`.

After a CuTe forward on Ada, Hopper or SM120, `auto` chooses CuTe gradients
for full and causal attention, wider windows and longer sparse lists.
Native gradients avoid the extra conversion passes for short lists
(512 or fewer query tokens per KV tile on average) and narrow windows.
The window cutoff depends on the chip, head width and local query count.
For up to 128 keys on Hopper, or up to 64 keys at width 64 on Ada,
the default also uses native forward. Both directions can be requested
separately. On other chips, the default backward remains native.
Changing Triton tuning selects Triton backward
in `auto` and conflicts with explicit `mosaic` or `fa4` backward.
Under `flex`, the defaults are `backward_tile=64`, `num_warps=4`
and `num_stages=2`.
