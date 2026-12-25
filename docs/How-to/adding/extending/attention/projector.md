# Extend an Attention Projector

???+ warning "Coming Soon"
    Heyoooo so I ran out of time writing docs as I have to do actual machine learning. I'll eventually catch this up but as of right now here's my friend `gpt-6-astra` who will do the talking.

---

The [layer](layer.md) calls its [projector](../../../../Reference/model/attention/projector/base.md) twice.
`input` runs before attention. `output` runs after it.

| Hook | Input | Return |
|---|---|---|
| `input(x, positions, **kwargs)` | Token vectors and their positions | [`Projections`](../../../../Reference/model/attention/projector/base.md#theseus.model.attention.projector.base.Projections) with queries (`q`), keys (`k`) and values (`v`) |
| `output(y)` | One result per query head | One vector per token |

Token vectors have shape `[batch, tokens, features]`.
Each of `q`, `k`, `v` and `y` has shape
`[batch, tokens, heads, features per head]`.
Queries can have more heads than keys.

## Extension Example

[`RotaryProjector`](../../../../Reference/model/attention/projector/rope.md) overrides `input`.
It rotates queries and keys using each token’s position.
It keeps the original values and inherits `output`.

```python
from dataclasses import replace

from theseus.model.attention import SelfAttention
from theseus.model.attention.projector import Projector
from theseus.model.layers.rope import RotaryPosEncoding

class RotaryProjector(Projector):
    def setup(self):
        super().setup()
        self.rope = RotaryPosEncoding(self.head_dim)

    def input(self, x, positions, **kwargs):
        heads = super().input(x, positions, **kwargs)
        q, k = self.rope(heads.q, heads.k, t=positions)
        return replace(heads, q=q, k=k)

class RopeAttention(SelfAttention):
    PROJECTOR = RotaryProjector
```

Set `PROJECTOR` on your [layer](layer.md#install-the-layer) the same way.
