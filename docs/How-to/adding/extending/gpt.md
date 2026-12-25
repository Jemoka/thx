# Extend GPT

???+ warning "Coming Soon"
    Heyoooo so I ran out of time writing docs as I have to do actual machine learning. I'll eventually catch this up but as of right now here's my friend `gpt-6-astra` who will do the talking.

---

Inherit `theseus.model.models.base.GPT` to change part of the language model
while keeping its embeddings, transformer stack, and loss implementation.

```python
from theseus.config import field
from theseus.model.models.base import GPT

class ScaledGPT(GPT):
    logit_scale: float = field("architecture/logit_scale", default=1.0)

    def unembed(self, x, targets=None):
        logits, _ = super().unembed(x)
        logits = logits * self.logit_scale
        return logits, self.loss(logits, targets) if targets is not None else None
```

The inherited `__call__()` runs `embed → decode → unembed`.
GPT computes cross-entropy in chunks inside `unembed()`. To change the
logits first, omit targets from `super().unembed(x)` and call `self.loss()`
on the changed logits.

| Override | Contract |
|---|---|
| [`embed(idx, deterministic=False, **kwargs)`](#scale-embeddings) | Token IDs `[B, T]` → features `[B, T, C]` |
| [`decode(x, padding_mask=None, deterministic=False, **kwargs)`](#change-layer-execution) | Features → features; runs the blocks |
| [`unembed(x, targets=None)`](#scale-logits) | Return `(logits, loss)` |
| [`loss(logits, targets)`](#change-the-loss) | Call explicitly to score logits. Ignores targets equal to `-1` |
| [`setup_blocks()`](#replace-the-block) and [`components()`](#replace-the-block) | Construct the block stack and declare its configurable children |

`__call__()` returns `(logits, loss)`, with `loss=None` when no targets are given.
Preserve that contract for the default trainer. Forward padding masks and
`deterministic` when changing layer execution. Call `measure()` in a custom
`decode()` if you want to retain residual diagnostics.

Set your trainer's `MODEL` to your subclass; models have no registration decorator.
The examples below override one stage at a time.

## Positional inputs

Set `architecture/pos_embed/type` to one of the following values.

| Type | Input embeddings | Attention |
|---|---|---|
| `rope` (default) | Tokens only | Rotate queries and keys |
| `learned` | Add the learned `wpe` table | Standard |
| `sinusoidal` | Add fixed sine and cosine channels | Standard |
| `nope` | Tokens only | Standard |

This setting replaces the three flags `rope`, `nope` and `sinusoidal_positions`.
For an old configuration with all three disabled, select `learned`.
Move `sinusoidal_base` and `rope_theta` under `architecture/pos_embed`.
Both default to 10000 for GPT. Grouped attention also reads `rope_scaling`
and `partial_rotary_factor` from this section.

The fixed encoding follows Vaswani et al. (2017,
[section 3.5](https://arxiv.org/html/1706.03762v7#S3.SS5)).
`PE[p, 2i] = sin(p / base**(2i / n_embd))` and
`PE[p, 2i+1] = cos(p / base**(2i / n_embd))`.
It allocates no parameter table, computes phases in FP32, and casts to
the residual dtype before addition. Odd widths retain a final sine channel.

`setup_positions()` and `positions(x, padding_mask=...)` are shared GPT
methods used by GPT and Thoughtbubbles (including Scratchbubbles). Models that
override setup or token embedding can call these methods to reuse the same
positional policy. Real tokens start at position zero under left padding.
Positions are added once at input; fork copies retain source positional content.
This option changes the positional encoding only: token embeddings retain their
existing scale, without the original Transformer's separate square-root-width
rescaling. Defaults and learned-position parameter paths remain unchanged.

During generation, `InferenceJob` supplies `positions` to both the embedding
and attention layers. With two left pads followed by A and B, the next
token uses position 2 and cache slot 4. If you call `model.apply` directly
with learned or sinusoidal embeddings, pass the continuing `positions`
for each cached chunk. Use an integer array shaped `[tokens]` or
`[batch, tokens]`. Without it, input embeddings count from zero in each call.

## Scale embeddings

Keep token lookup, positional embeddings, and dropout; scale their result.
The following examples use the `GPT` import above.

```python
class ScaledEmbeddings(GPT):
    def embed(self, idx, deterministic=False, **kwargs):
        return 0.5 * super().embed(idx, deterministic=deterministic, **kwargs)
```

## Change layer execution

Reverse the order of the existing blocks. Preserve mask/dropout arguments and
`measure()` so residual diagnostics still work.

```python
class ReversedGPT(GPT):
    def decode(self, x, padding_mask=None, deterministic=False, **kwargs):
        for depth, block in enumerate(reversed(self.blocks)):
            residual = x
            x = block(x, padding_mask=padding_mask, deterministic=deterministic, **kwargs)
            self.measure(x, residual, depth, padding_mask)
        return x
```

## Scale logits

`unembed()` includes final normalization and the tied output projection. This
changes the logits used both for prediction and for the inherited loss.

```python
class HalfLogits(GPT):
    def unembed(self, x, targets=None):
        logits, _ = super().unembed(x)
        logits = logits * 0.5
        return logits, self.loss(logits, targets) if targets is not None else None
```

## Change the loss

Add a logit penalty, excluding ignored target positions just as the base loss does.

```python
import jax.numpy as jnp

class PenalizedLogits(GPT):
    def unembed(self, x, targets=None):
        logits, loss = super().unembed(x, targets)
        if loss is None:
            return logits, None
        valid = targets != -1
        penalty = jnp.mean(logits.astype(jnp.float32) ** 2, axis=-1)
        penalty = jnp.sum(penalty * valid) / jnp.maximum(valid.sum(), 1)
        return logits, loss + 1e-4 * penalty
```

## Replace the block

GPT calls `setup_blocks()` once during setup. Return the layers in execution
order. Flax registers them as `blocks_0`, `blocks_1`, and so on. The inherited
`decode()` runs them in that order.

By default GPT builds `RoPEBlock` for `architecture/pos_embed/type: rope`
and `Block` for every other position mode. This example scales the output of
the third block in each group of four. A five-layer model scales only layer 2
(counting from zero).

```python
from theseus.config import configure, field
from theseus.model.block import RoPEBlock

class ScaledBlock(RoPEBlock):
    scale: float = field("architecture/block_scale", default=1.0)

    def __call__(self, x, **kwargs):
        return super().__call__(x, **kwargs) * self.scale

class CustomBlocksGPT(GPT):
    @classmethod
    def components(cls):
        return [*super().components(), ScaledBlock]

    def setup_blocks(self):
        return [
            configure(ScaledBlock if i % 4 == 2 else RoPEBlock)
            for i in range(self.n_layers)
        ]
```

Both block types in this example use rotary attention. To follow the configured
position mode for other layers, start with `blocks = list(super().setup_blocks())`,
replace the entries you want to change and return `blocks`.

**Add new configurable children to `components()`** so that `gather()` finds
their settings. Here it makes `architecture/block_scale` available. The
`setup_blocks()` override controls which layers use that setting.
