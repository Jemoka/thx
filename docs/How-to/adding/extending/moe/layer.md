# Extend a Mixture of Experts Layer

A [`MoE` layer](../../../../Reference/model/moe/base.md) takes a batch of
token embeddings and returns one vector for every position. The input
and output have shape `[batch, length, width]`. The layer fits in the same
place in a transformer block as [an MLP](../mlp.md).

## Layer hooks

Choose the smallest change that does what you need.

| Method | What to supply |
|---|---|
| `components()` | The classes whose configuration fields you need, including the [expert](expert.md). |
| `setup_experts()` | The result of calling `self.make_experts_with(YourMLP)` with the expert class. |
| `setup_router()` | A layer that gives each token one score per expert. |
| `route(x, **kwargs)` | A pair of [weights and expert IDs](router.md#choose-the-experts) for every token. |

For example, to use SwiGLU you only need to change the first two methods.
The existing router can score the same tokens and combine their answers
in the same way.

## Example

Try four experts with a single sequence of two real tokens and one
padding position. Each token picks two experts. `True` in the mask
keeps a token.

```python
import jax
import jax.numpy as jnp

from theseus.config import build, configuration, configure
from theseus.model.layers.mlp import QwenMLP
from theseus.model.moe import MoE


class GatedMoE(MoE):
    @classmethod
    def components(cls):
        return [QwenMLP]

    def setup_experts(self):
        return self.make_experts_with(QwenMLP)


config = build(*GatedMoE.gather())
config.architecture.moe.n_experts = 4
config.architecture.moe.n_experts_per_token = 2
config.architecture.n_embd = 8
config.architecture.intermediate_size = 16

with configuration(config):
    layer = configure(GatedMoE)
    tokens = jnp.ones((1, 3, config.architecture.n_embd))
    keep = jnp.array([[True, True, False]])
    variables = layer.init(jax.random.key(0), tokens, deterministic=True)
    answers = layer.apply(
        variables, tokens, padding_mask=keep, deterministic=True
    )

print(answers.shape)  # (1, 3, 8)
assert jnp.all(answers[~keep] == 0)
```

`make_experts_with` gives each expert its own weights and dropout key.
Two real tokens choosing two experts each make four assignments.
`pack_and_sort` puts assignments for the same expert next to one another.
[`ragged_vmap`](../../../../Reference/model/moe/ragged_vmap/linen.md)
gives each call to `QwenMLP` one embedding of shape `[width]` and that
expert's parameters. The two answers for each token are weighted and summed.
Padding makes no assignments.

Your own [MLP](../mlp.md) should accept `deterministic` and return one vector
of the same width.

## Choose the number of experts

| Setting under `architecture.moe` | Default | In the example |
|---|---:|---:|
| `n_experts` | 8 | 4 |
| `n_experts_per_token` | 2 | 2 |

Each token must choose at least one expert and at most `n_experts`.
If you construct the layer directly, the corresponding arguments are
`GatedMoE(num_experts=4, experts_per_token=2)`. Keep the configuration
active during initialization and application so the layer can configure
its children.

## Install the layer

Continue from the example above. Inherit the block's normalization,
attention and residual connections. Add `GatedMoE` to the components and
return an instance from [`setup_mlp()`](../block.md#replace-a-child).

```python
from theseus.model.block import Block


class GatedBlock(Block):
    @classmethod
    def components(cls):
        return [*super().components(), GatedMoE]

    def setup_mlp(self):
        return configure(GatedMoE)
```

Build the model configuration with `GatedBlock` in the model's
[`components()` and `setup_blocks()`](../gpt.md#replace-the-block).
The block passes `deterministic` and `padding_mask` to the layer.
A padded position gets a zero answer from the MoE. The block's residual
connection still carries the input at that position.

## Keep the routing operations together

The inherited `__call__()` asks the router for choices, puts rows for each
expert together, runs the experts, and adds the weighted answers in the
original token order. Theseus looks for this sequence when it
[combines computation and communication](parallelism.md).

An override of `make_experts_with()`, `pack_and_sort()`, `combine()` or
`__call__()` that skips the corresponding base method triggers a warning
when it runs. If you need to change the inputs, pass them to the method
on `super()`. Calling the base method preserves its operations, but other
changes can still prevent the compiler from combining them.
