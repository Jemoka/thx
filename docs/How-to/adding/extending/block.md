# Extend a Transformer Block

???+ warning "Coming Soon"
    Heyoooo so I ran out of time writing docs as I have to do actual machine learning. I'll eventually catch this up but as of right now here's my friend `gpt-6-astra` who will do the talking.

---

Inherit `theseus.model.block.block.Block` to change the sublayers or residual
connections within one transformer layer. Its input and output are `[B, T, C]`.

The base computation is:

```python
x_attn = x + self.attn(self.ln_1(x), **kwargs)
x_out = x_attn + self.mlp(self.ln_2(x_attn), **kwargs)
```

| Override | Use it for |
|---|---|
| [`setup_attention()`](attention/layer.md#install-the-layer) | Return the layer that `setup()` assigns to `self.attn` |
| [`setup_mlp()`](#replace-a-child) | Return the feed-forward layer that `setup()` assigns to `self.mlp` |
| [`setup()`](#replace-a-child) | Assemble the normalizers, attention and MLP |
| [`components()`](#replace-a-child) | Declare the configurable classes that `gather()` should visit |
| [`__call__(x, **kwargs)`](#change-residual-computation) | Change residual ordering or sublayer computation |
| [`flops(seq)`](#update-the-flop-estimate) | Account for added or replaced computation |

`Block.setup_attention()` returns `SelfAttention`. Its subclass `RoPEBlock`
overrides this method to return `RopeAttention`. Both share the same
`setup()` and the same `attn` checkpoint path.
GPT chooses between the two in `setup_blocks()` using `architecture/pos_embed/type`.
Pass the same keywords to attention and the MLP.
Built-in MLPs ignore unused keywords.

Install your block in a [GPT subclass](gpt.md): update its `setup_blocks()` to construct
that block and its `components()` to declare it. Declaring a new block class
alone does not change the model.

## Replace a child

To [replace attention](attention/layer.md#install-the-layer), add the new layer
to `components()` and return it from `setup_attention()`. Keeping the inherited
entries lets `gather()` discover their settings too. Only the returned attention
layer gets instantiated.

To change only the MLP, return it from `setup_mlp()`. The inherited `setup()`
keeps both normalizers and the block's choice of attention.

```python
from theseus.config import configure
from theseus.model.block import Block
from theseus.model.layers import MLP

class UnscaledMLP(MLP):
    layer_scaling: bool = False

class CustomMLPBlock(Block):
    @classmethod
    def components(cls):
        return [*super().components(), UnscaledMLP]

    def setup_mlp(self):
        return configure(UnscaledMLP)
```

[Install the block in GPT](gpt.md#replace-the-block) through `setup_blocks()`.

## Change residual computation

Scale the block's update while keeping its incoming residual unchanged.

```python
class HalfUpdateBlock(Block):
    def __call__(self, x, **kwargs):
        output = super().__call__(x, **kwargs)
        return x + 0.5 * (output - x)
```

## Update the FLOP estimate

For a block that calls attention twice, count it twice. This is an example pair
of computation and accounting overrides; it uses the two inherited normalizers.

```python
class TwiceAttentionBlock(Block):
    def __call__(self, x, **kwargs):
        x = x + self.attn(self.ln_1(x), **kwargs)
        x = x + self.attn(self.ln_1(x), **kwargs)
        return x + self.mlp(self.ln_2(x), **kwargs)

    def flops(self, seq):
        return 2 * self.attn.flops(seq) + self.mlp.flops(seq)
```
