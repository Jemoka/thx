# Extend an Attention Mask

???+ warning "Coming Soon"
    Heyoooo so I ran out of time writing docs as I have to do actual machine learning. I'll eventually catch this up but as of right now here's my friend `gpt-6-astra` who will do the talking.

---

A [mask](../../../../Reference/model/attention/mask/base.md) answers one question.
Can query `i` read key `j` on this head?

Set `MASK` on your [layer](layer.md#extension-example) to a mask class.
Choose the closest existing mask before writing your own.

| Mask | Keys query `i` can read |
|---|---|
| `Mask` | Every key |
| `Causal` | Key `i` and all earlier keys |
| `CausalWindow` | Key `i` and the preceding `window - 1` keys |

## Mask hooks

| Override | When to use it |
|---|---|
| `key_offsets` | Each query reads a continuous range including itself. |
| `__call__(i, j, head=None)` | Keys have gaps or different heads use different masks. |
| The [layer’s `build_mask`](layer.md#layer-hooks) | Choose a different mask for each call. |

`key_offsets` returns the first and last offsets from `i`.
Both ends count. Use `None` for an unrestricted end.
For example, `(-2, 0)` lets query 5 read keys 3 through 5.

`__call__` returns `True` for each allowed pair.
Use array operations because the indices can be arrays.
Call `super().__call__(i, j, head)` to keep inherited restrictions.

Indices start at zero and count left padding.
During decoding, `i` already includes cached tokens.
The layer hides padded keys separately.

| Index | Meaning | Size supplied by the layer |
|---|---|---|
| `i` | Query position | `q_max` incoming queries |
| `j` | Key position | `k_max` keys, including unused cache slots |
| `head` | Query head number | `h_max` query heads across all devices |

## Extension Example

[`Causal`](../../../../Reference/model/attention/mask/causal.md) sets only the upper bound.
[`SelfAttention`](../../../../Reference/model/attention/layer/base.md) selects it with `MASK = Causal`.

```python
from theseus.model.attention.mask import Mask

class Causal(Mask):
    @property
    def key_offsets(self):
        return None, 0
```
