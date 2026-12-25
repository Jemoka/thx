# Extend an Attention Modifier

???+ warning "Coming Soon"
    Heyoooo so I ran out of time writing docs as I have to do actual machine learning. I'll eventually catch this up but as of right now here's my friend `gpt-6-astra` who will do the talking.

---

A [modifier](../../../../Reference/model/attention/modifier/base.md) changes a query’s score for a key.
It runs before masking and softmax.
Set `MODIFIER` on the [layer](layer.md) to a class.

| `MODIFIER` | What it does |
|---|---|
| `None` | Leaves scores unchanged |
| [`ALiBi`](../../../../Reference/model/attention/modifier/alibi.md) | Penalizes distant keys |
| [`Softcap`](../../../../Reference/model/attention/modifier/softcap.md) | Limits large scores |

## Modifier hooks

Inherit from `Modifier`. Override `__call__`.
Return one score for each input score.

| Argument | What you receive |
|---|---|
| `scores` | Scaled query-key products in float32 |
| `i`, `j` | Query and key positions, counting left padding |
| `head` | Query head number across all devices |
| `modifications` | Optional data for the query or key |

Indices start at zero.
Use elementwise operations. Scores may arrive in groups.
Declare floating-point weights in `setup()`.
Avoid `@nn.compact`, randomness and state changes inside `__call__`.

## Per-token data

Set `FETCH_WITH` when your modifier needs data from tokens.
Pass that data to the layer as `modifications`.
Each array has shape `[batch, tokens]`.

| `FETCH_WITH` | What each score receives |
|---|---|
| `None` | Nothing. Omit `modifications`. |
| `FetchWith.QUERY` | Data for query `i` |
| `FetchWith.KEYVALUE` | Data for key `j` |

During decoding, supply only the new tokens’ data.
The layer caches key data alongside the keys.

## Extension Example

Here each key supplies a bias.
The modifier learns how strongly to apply it.

```python
import flax.linen as nn
from theseus.model.attention import RopeAttention
from theseus.model.attention.modifier import FetchWith, Modifier

class KeyBias(Modifier):
    FETCH_WITH = FetchWith.KEYVALUE

    def setup(self):
        self.gain = self.param("gain", nn.initializers.ones, ())

    def __call__(self, scores, i, j, head, modifications=None):
        return scores + self.gain * modifications["bias"]

class BiasedAttention(RopeAttention):
    MODIFIER = KeyBias
```

[Install the layer](layer.md#install-the-layer) using `BiasedAttention`.
Pass `bias` with shape `[batch, tokens]` on every call.

```python
y = self.attn(x, modifications={"bias": bias})
```
