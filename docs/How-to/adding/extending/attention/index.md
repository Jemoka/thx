# AttentionX

???+ warning "Coming Soon"
    Heyoooo so I ran out of time writing docs as I have to do actual machine learning. I'll eventually catch this up but as of right now here's my friend `gpt-6-astra` who will do the talking.

---

![Theseus AttentionX. “Mom, can we have attention?” At home, SelfAttention sets PROJECTOR, MASK and CORE.](../../../../assets/attentionx.png)

AttentionX is theseus' attention infrastructure.
Its meant to be an extensible, multi-backend attention system that supports most type of sequence-wide operations. To use attention, have a look at [the layers](../../../../Reference/model/attention/layer/index.md) available.
You are here to extend things, so let's get started.

An AttentionX attention is built up from the following basic
[prototype](../../../../Reference/model/attention/base.md).

```python
from theseus.model.module import Module

class Attention(Module):
    PROJECTOR = ...
    MASK = ...
    MODIFIER = None
    CORE = ...
    SUPPORTS_KV_CACHE = True

    def compute_inputs(self, x, padding_mask, **kwargs):
        """Project new tokens into queries, keys and values."""

    def update_kv_cache(self, keys=None, values=None, padding_mask=None, **kwargs):
        """Save and retrieve keys and values between calls."""

    def build_mask(
        self,
        q,  # [batch, queries, query heads, features per head]
        k,  # [batch, keys, key heads, features per head]
        **kwargs,
    ):
        """Choose which keys each query can read."""

    def compute_attn(self, heads, mask, padding_mask, offset, **kwargs):
        """In self-attention, take a weighted sum of visible values."""

    def compute_outputs(self, y, padding_mask, *, deterministic):
        """Merge the results into one vector per token."""
```

Notice that each attention layer has **components** and **hooks**. A component is a class the layer uses. A hook is a method you can override.

`q` and `k` and stuff above is mostly self-explanatory in terms of what types they are. `heads` is a [`Projections`](../../../../Reference/model/attention/projector/base.md#theseus.model.attention.projector.base.Projections) object holding `q`, `k` and `v`.

| Attribute | What it does |
|---|---|
| [`PROJECTOR`](projector.md) | Creates queries, keys and values. Merges the results. |
| [`MASK`](mask.md) | Decides which keys each query can read. |
| [`MODIFIER`](modifier.md) | Optionally changes each query’s score for a key. |
| [`CORE`](core.md) | Combines values into one result per query head. |
| [`SUPPORTS_KV_CACHE`](layer.md#the-cache) | Allows the layer to reuse state between calls. |

## Replace a component

We recommend building an attention by inheriting from tis closest ancestors, and overriding the fuctions it needs.

```python
from theseus.model.attention import RopeAttention
from theseus.model.attention.mask import CausalWindow

class WindowAttention(RopeAttention):
    MASK = CausalWindow
```

## What do you want to change?

| Guide | What you’ll change |
|---|---|
| [Layer](layer.md) | Install a full [`WindowAttention` layer](layer.md#install-the-layer) in a [block](../block.md). |
| [Backend](backend.md) | Implement attention on a device. |
| [Backend selection](dwim.md) | Register a [backend](../../../../Design/attention-backends.md) so Theseus can select it. |
