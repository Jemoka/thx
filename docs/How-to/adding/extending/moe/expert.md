# Write an Expert

The [router](router.md) picked your expert for a token. What does your
expert see? One vector. If the layer takes embeddings of width 128,
your expert gets 128 numbers and returns 128 numbers.

Start with the [MLP](../mlp.md) you would use in a regular block.
The [layer example](layer.md#example) uses `QwenMLP` as it is.
To use your own class, put it in two places.

| Method on `MoE` | What to return |
| --- | --- |
| `components()` | The classes to configure, including your MLP |
| `setup_experts()` | `self.make_experts_with(YourMLP)` |

Pass the class itself to `make_experts_with`. It gives each expert its
own parameters and dropout key. To give the experts a different hidden
width from the rest of the model, pass `intermediate_size` here too.

## Give an expert a parameter

Suppose we want to learn a gain for each hidden feature. A gain of
one leaves that feature alone. Start every gain at one and let each
expert learn its own values.

```python
import jax
import jax.numpy as jnp
from flax import linen as nn

from theseus.config import build, configuration, configure
from theseus.model.axes import Axes
from theseus.model.layers.mlp import MLP
from theseus.model.moe import MoE


class ScaledMLP(MLP):
    @nn.compact
    def __call__(self, x, deterministic=False):
        hidden = jax.nn.silu(self.c_fc(x))
        init_gain = nn.with_logical_partitioning(
            nn.initializers.ones, (Axes.N_EMBD_FF.value,)
        )
        gain = self.param("gain", init_gain, hidden.shape)
        answer = self.c_proj(hidden * gain.astype(hidden.dtype))
        return nn.Dropout(self.dropout)(answer, deterministic=deterministic)


class ScaledMoE(MoE):
    @classmethod
    def components(cls):
        return [ScaledMLP]

    def setup_experts(self):
        return self.make_experts_with(ScaledMLP)
```

How many gains did we just make? Try four experts with 16 hidden
features each.

```python
config = build(*ScaledMoE.gather())
config.architecture.moe.n_experts = 4
config.architecture.n_embd = 8
config.architecture.intermediate_size = 16

with configuration(config):
    layer = configure(ScaledMoE)
    tokens = jnp.ones((1, 2, config.architecture.n_embd))
    variables = layer.init(jax.random.key(0), tokens, deterministic=True)

gains = variables["params"]["experts"]["gain"]
print(gains.value.shape)  # (4, 16)
print(gains.names)  # ('n_expert', 'n_embd_ff')
```

Inside `ScaledMLP`, `hidden.shape` is just `(16,)`. The
[Linen map](../../../../Reference/model/moe/ragged_vmap/linen.md)
adds the expert dimension to the checkpoint. If a token goes to expert
2, that expert sees row 2 of the table.

## Place the weights on devices

The names on the initializer tell the trainer how to divide the table
between devices. Supply the names for **one expert**. Linen prepends
`n_expert` to each parameter that already has logical axis names.

| Inside one expert | Names to give the initializer |
| --- | --- |
| One scalar | `()` |
| A vector kept whole on each tensor rank | `(None,)` |
| A gain or bias along the hidden features | `(Axes.N_EMBD_FF.value,)` |
| An input projection | `(Axes.N_EMBD.value, Axes.N_EMBD_FF.value)` |

With 128 experts, mapping `n_expert` to eight devices stores 16 rows
per device. A tensor-parallel rule for `n_embd_ff` can split each row
across more devices. See [how to read the mesh](parallelism.md#read-the-mesh).

An ordinary initializer still creates separate expert weights. It leaves
the table unnamed, so a trainer using Linen's partition specs can store
the whole table on each device and gather its gradients. In `nn.Dense`,
the kernel and bias each have their own initializer. Name both if you
want to partition both.

## What does a closure share?

A function can read an array from the code around it. This is called a
closure. Every expert sees that whole array. A dimension of length two
could mean two features or two experts. The map can't guess.

Here's what the [map](../../../../Reference/model/moe/ragged_vmap/vmap.md)
does under the layer. Both experts use the same two feature gains, but
each adds its own bias. The first two tokens go to expert 0 and the
last goes to expert 1.

```python
import jax.numpy as jnp
from theseus.model.moe.ragged_vmap import Group, Split, ragged_vmap

shared_gains = jnp.array([1., 0.5])


def adjust(token, bias):
    return token * shared_gains + bias


tokens = jnp.array([[2., 4.], [1., 2.], [3., 6.]])
biases = jnp.array([[0., 1.], [1., 0.]])
apply = ragged_vmap(
    adjust,
    group_sizes=jnp.array([2, 1]),
    in_axes=(Split(0), Group(0)),
)
print(apply(tokens, biases).tolist())  # [[2.0, 3.0], [1.0, 2.0], [4.0, 3.0]]
```

`Split(0)` takes a row per token. `Group(0)` takes a row per expert.
The zero in each marker names the first dimension. In a normal `MoE`,
declare an expert's bias with `self.param` and the layer handles this
lookup for you.

If you call the map directly, pack every token input in the same expert
order. Give each expert a nonnegative count. Their sum must fit the
buffer. A smaller sum makes the remaining rows padding. In this example,
`[2, 0]` would leave the third token out. Invalid counts traced under
`jit` or a row order that disagrees with the counts give undefined results.

If you want a whole extra MLP that runs on every token, see
[`SharedGatedMoE`](../../../../Reference/model/moe/shared.md).
It adds a separately weighted answer to the routed answers.

## Know what can change when you split the batch

An expert can mix the features of its token. It can't average over
other tokens assigned to it or accumulate their values in a running
statistic. To measure expert load, use the
[counts from the layer](training.md#count-assignments-during-training).

Keep every projection matrix finite, even for an expert with no tokens.
A dense implementation can multiply unused weights by zero, so a
`NaN` in one expert can spoil another expert's answer.

The default layer maps the `params` collection and the `params` and
`dropout` random streams. Extra collections or streams need their own
mapping in `setup_experts()`. Pass `rngs={"dropout": key}` to `apply`
during training.

Changing which tokens share a device can change a token's position
within its expert and hence its dropout mask. When comparing two runs,
start with `deterministic=True` and check the
[chosen IDs](router.md#choose-the-experts) before comparing gradients.
