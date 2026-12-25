# Extend an Attention Core

???+ warning "Coming Soon"
    Heyoooo so I ran out of time writing docs as I have to do actual machine learning. I'll eventually catch this up but as of right now here's my friend `gpt-6-astra` who will do the talking.

---

The [core](../../../../Reference/model/attention/core/base.md) takes projected
queries, keys and values. It returns `(y, payload)`.
Each query head gets one result in `y`.
The [projector](projector.md) merges those results.
The [layer](layer.md#the-cache) saves the payload for later.
Ordinary attention returns `(y, None)`.

## Core hooks

For dot-product attention, inherit from `Core`.
Keep its `__call__` method.
It runs these steps in order.

| Step | What it does | Example |
|---|---|---|
| `preprocess_qkv(heads, **kwargs)` | Changes queries, keys or values for this call | `ForkingCore` weights each value by its branch probability |
| `attend(inputs, backend)` | Splits examples and heads across devices, then calls [`dwim`](dwim.md) | Each device runs attention on its own heads |
| `postprocess_attn(y, heads)` | Changes the result before the output projection | `GatedCore` scales each feature of `y` |

The first and last methods return their inputs unchanged by default.
Override either without calling `super()`.
Keep `attend` to inherit device placement and backend selection.

## Extension Example

Qwen 3.5 learns a number for each output feature.
Its projector stores these numbers in `heads.gate`.
A sigmoid turns each number into a factor between zero and one.

Override `postprocess_attn` and select both classes on the layer.

```python
import jax
from flax.linen import nowrap

from theseus.model.attention import GroupedSelfAttention
from theseus.model.attention.core import Core
from theseus.model.attention.projector import GatedGroupedProjector, GatedProjections


class GatedCore(Core):
    @nowrap
    def postprocess_attn(self, y, heads):
        if not isinstance(heads, GatedProjections):
            raise TypeError("GatedCore requires GatedProjections")
        return y * jax.nn.sigmoid(heads.gate)


class Qwen35Attention(GroupedSelfAttention):
    PROJECTOR = GatedGroupedProjector
    CORE = GatedCore
```

`@nowrap` keeps this calculation inside the existing Flax call.
Both `y` and `heads.gate` have shape
`[batch, queries, heads, features]`.
See [Qwen35Attention](../../../../Reference/model/attention/layer/grouped.md)
for the full layer.

## Overriding `preprocess_qkv`

Override `preprocess_qkv` to change what attention reads.
Return the updated projections.
For example, [ForkingCore](../../../../Reference/model/attention/core/forking.md)
receives a log probability for each copy of a token.
It multiplies the copy’s value by that probability.
It can also put the log probability in the last key feature.
The layer passes `cumulative_scores` through `**kwargs`.

## Overriding `__call__`

Override `__call__` when replacing dot-product attention itself.
[GatedDeltaCore](../../../../Reference/model/attention/core/delta.md)
uses a matrix to remember earlier tokens.

1. Read the previous matrix from `payload["gd_state"]`.
2. Start with zeros when `payload` is `None`.
3. Update the matrix using the incoming heads.
4. Return `y, {"gd_state": next_state}`.

The layer writes the cache. The core only returns arrays.

## Device placement in `attend`

A **logical axis** names what a dimension represents, such as query heads.
A **mesh axis** names a group of devices sharing the work.
The model maps each logical axis to zero or more mesh axes.

With 16 query heads and two key/value heads,
each key/value head serves eight queries at each position.

```text
device             0       1       2       3
query heads       0–3     4–7    8–11   12–15
key/value head     0       0       1       1
```

Each device needs the full sequence for its heads.
Masks see the original head numbers.
Device 2 starts at head 8.

An outer `jax.shard_map` may already split examples or heads.
`Core` splits only the remaining mesh axes.
When the caller split both, `Core` calls `dwim` directly.

Set `check_vma=False` on the outer map for JAX 0.10.2.
Its replication check rejects Splash and some nested gradients.
