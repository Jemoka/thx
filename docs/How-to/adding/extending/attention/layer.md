# Extend an Attention Layer

???+ warning "Coming Soon"
    Heyoooo so I ran out of time writing docs as I have to do actual machine learning. I'll eventually catch this up but as of right now here's my friend `gpt-6-astra` who will do the talking.

---

A **layer** is the attention module your block calls.
Use `SelfAttention` for standard attention.
Use `RopeAttention` for rotary positions.
Both accept and return `[batch, tokens, features]` arrays.

## Layer components

Inherit from an existing layer.
Set these class attributes to replace whole components.

| Attribute | What to supply |
|---|---|
| `PROJECTOR` | A [projector](projector.md) class that creates and merges heads |
| `MODIFIER` | An optional [score modifier](modifier.md) class |
| `MASK` | A [mask](mask.md) class that chooses readable keys |
| `CORE` | A [core](core.md) class that combines values |
| `SUPPORTS_KV_CACHE` | Set to `False` to disable caching |

## Layer hooks

Keep the inherited `__call__` to run the other steps.
See [Attention](../../../../Reference/model/attention/base.md) for the method signatures.

| In call order | Override this method to… | Return |
|---|---|---|
| `compute_inputs` | Change positions or prepare additional inputs | Projected heads, key padding, query offset, payload |
| ↳ `update_kv_cache` | Change how the layer saves state | Cached keys, values, padding flags, payload |
| `build_mask` | Choose a mask using call arguments | A mask |
| `compute_attn` | Change what the layer passes to the core | One output per query head |
| `compute_outputs` | Change how heads become token vectors | One vector per incoming token |

Call `super()` to keep the existing behavior.
For example, `super().compute_outputs(...)` projects the heads,
zeros padded rows and applies dropout once.
Masking after projection also removes the bias from padded rows.

## Mask arguments

| Argument | Shape | What True means |
|---|---|---|
| `padding_mask` | `[batch, incoming tokens]` | This token is real |
| `attention_mask` | `[batch, heads, queries, keys]` | This query may read this key |

Numeric padding flags convert to booleans. Zero means False.
An attention table must already be boolean.
It replaces the usual mask, including causality.
Padding still hides keys. Size-one table dimensions broadcast.
During cached decoding, include unused key slots.

## The cache

Pass `mutable=["cache"]` to `apply`.
Use `update_kv_cache()` inside the layer to read state.
Missing entries are `None`.
The **payload** holds any extra arrays the layer saves.

| Pass to `update_kv_cache` | What the layer saves |
|---|---|
| Keys, values and optional padding flags | One slot per token |
| Tokens and `payload={"modifications": data}` | Each key's data in its slot |
| Only `payload` | Replace the previous state without allocating slots |

For example, [GatedDeltaNet](../../../../Reference/model/attention/layer/delta.md)
reads the last few projections in `compute_inputs`.
Its projector returns the next history under `conv_state`.
Its core returns the next matrix under `gd_state`.
The inherited `compute_attn` saves both in one payload.

### Cache positions

The first call allocates `cache_max_len` slots.
The offset counts occupied slots, including left padding.

```
token       PAD PAD A B | C
cache slot    0   1 2 3 | 4
position      -   - 0 1 | 2
```

When C arrives, the offset is 4.
The default rotary position is 2.
Let the layer compute positions during cached decoding.
Pass `positions` only to supply absolute rotary positions.
Restarting at zero would rotate C like A.
The core sees keys from the entire cache.
Padding flags hide unused slots.

If a chunk overflows, the cache stays unchanged.
Discard that output. Prefill again with a larger cache.
See [`update_kv_cache`](../../../../Reference/model/attention/base.md#theseus.model.attention.base.Attention.update_kv_cache) for overflow reporting.

## Extension Example

Let each token read itself and two previous tokens.
Inherit from `RopeAttention` to keep its position encoding.
Choose `CausalWindow` to limit how far back queries read.

```python
from theseus.model.attention import RopeAttention
from theseus.model.attention.mask import CausalWindow

class WindowAttention(RopeAttention):
    MASK = CausalWindow
```

## Install the layer

Declare `WindowAttention` in `components()` so Theseus can discover its settings.
Override [`setup_attention()`](../block.md#replace-a-child) to return the layer.
The inherited `Block.setup()` registers it under `attn` and builds both
normalizers and the MLP.

```python
from theseus.config import configure
from theseus.model.block import Block

class WindowBlock(Block):
    @classmethod
    def components(cls):
        return [*super().components(), WindowAttention]

    def setup_attention(self):
        return configure(WindowAttention)
```

## Check the layer

Build the settings for `WindowBlock`.
Set `architecture/sliding_window` to three.
Apply those settings with `configuration(cfg)`.

```python
import jax.numpy as jnp
from theseus.config import build, configuration

cfg = build(*WindowBlock.gather())
cfg.architecture.sliding_window = 3

with configuration(cfg):
    mask = configure(WindowAttention.MASK)
    print(mask(5, jnp.arange(6)))
```

Query 5 can read keys 3, 4, and 5.

```text
[False False False  True  True  True]
```

In the [`GPT.setup_blocks()` example](../gpt.md#replace-the-block), replace
`ScaledBlock` with `WindowBlock` in both `components()` and `setup_blocks()`.
Set the same window size in GPT’s configuration.
