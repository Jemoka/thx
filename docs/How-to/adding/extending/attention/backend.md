# Extend an Attention Backend

???+ warning "Coming Soon"
    Heyoooo so I ran out of time writing docs as I have to do actual machine learning. I'll eventually catch this up but as of right now here's my friend `gpt-6-astra` who will do the talking.

---

A backend runs attention on a device.
[`BaseAttentionBackend`](../../../../Reference/model/attention/backend/base.md)
computes the full table of query and key scores.
[`Builtin`](../../../../Reference/model/attention/backend/builtin.md)
uses JAX attention and handles unsupported inputs.

## Backend hooks

Inherit from `Builtin` to share its implementation.
Declare supported chips in `CHIPS` using Theseus `Chip` objects.
List supported data types in `DTYPES`.
Use `supports(inputs)` for any further constraints on input metadata.
Keep this check independent of array values and performance preferences.
Implement the local kernel in `compute(inputs)`.
`dwim` checks support after the core splits the heads.
Calling `compute` directly bypasses that check.
The [core](core.md) supplies this device’s examples and heads.
Each head receives the entire sequence.
Use `inputs.visibility()` to apply masks with global head numbers.

## Extension Example

`CpuXla` runs float32 attention on the CPU.
Save it in `theseus/model/attention/backend/cpu.py`.

```python
import jax
import jax.numpy as jnp

from theseus.base.chip import SUPPORTED_CHIPS
from theseus.model.attention.backend import Builtin

class CpuXla(Builtin):
    CHIPS = (SUPPORTED_CHIPS["cpu"],)
    DTYPES = (jnp.float32,)

    @classmethod
    def supports(cls, inputs):
        return (
            super().supports(inputs)
            and inputs.modification is None
            and inputs.q.shape[-1] == inputs.v.shape[-1]
        )

    def compute(self, inputs):
        q, k, v = inputs.q, inputs.k, inputs.v
        self.log_selection("cpu_xla")
        keep = inputs.visibility()
        y = jax.nn.dot_product_attention(q, k, v, mask=keep, implementation="xla")
        has_key = keep.any(axis=-1).transpose(0, 2, 1)
        return jnp.where(has_key[..., None], y, 0)
```

Call `self.log_selection(name)` when the kernel runs.
Call `self.warn_fallback(name, reason)` before switching implementations.
`inputs.visibility()` combines the mask, padding, and cache offset.
Its axes are `[batch, heads, queries, keys]`.
A query with no readable key must return zeros.
The output axes are `[batch, queries, query heads, value features]`.

[Register the backend](dwim.md#register-a-backend).
Compare outputs and gradients against `reference`.
Include left padding and queries with no readable keys.
