# Change the Router

Suppose a token goes to experts 2 and 0 with weights 0.6 and 0.3.
The [layer](layer.md#example) returns
`0.6 * expert_2(token) + 0.3 * expert_0(token)`.
The router decides both **which experts run** and **how much each
answer contributes**.

| To change… | Override on [`MoE`](../../../../Reference/model/moe/base.md) |
| --- | --- |
| The network that produces a score for each expert | `setup_router()` |
| Which scores win or how you weight their answers | `route(x, **kwargs)` |
| What each expert does with the token | [`setup_experts()`](expert.md) |

## Choose the experts

`route(x, **kwargs)` receives token embeddings of shape `[batch, length, width]`.
Call `self.router(x)` to get logits of shape `[batch, length, num_experts]`.
A logit is the raw score before you turn it into a weight.

Keep `**kwargs` in your override even if you only need `x`. The layer
passes `deterministic`, `padding_mask` and any extra block arguments.
For a [router loss](training.md#add-a-router-loss), use `kwargs["padding_mask"]`
to exclude padding. It has shape `[batch, length]` with `True` for real
tokens, or is `None` when every token counts.

Return `(weights, expert_ids)` in that order. Both arrays have shape
`[batch, length, experts_per_token]`. Match each floating-point weight
to the integer ID at the same position.

| For our token | First choice | Second choice |
| --- | ---: | ---: |
| `weights` | 0.6 | 0.3 |
| `expert_ids` | 2 | 0 |

Expert IDs are integers from 0 through `num_experts - 1`. The numbering
covers the whole layer. With four experts on two devices, the first
device might own 0 and 1 and the second 2 and 3. Use ID 2 to pick the
first expert on the second device.

The usual router applies softmax over **all** experts and keeps the
largest `experts_per_token` probabilities. Lower IDs win ties.
The selected weights can sum to less than one, as in the table.
With one choice, the winner keeps its probability. Normalizing that
one weight to one would make it constant and remove its gradient.

## Give each expert an independent score

Try a sigmoid instead of softmax. Raising one expert's logit now
increases its score without lowering the other scores.

```python
import jax
import jax.numpy as jnp

from theseus.config import build, configuration, configure
from theseus.model.moe import MoE


class SigmoidMoE(MoE):
    def route(self, x, **kwargs):
        logits = self.router(x).astype(jnp.float32)
        scores = jax.nn.sigmoid(logits)

        # The last dimension lists the experts for each token.
        order = jnp.argsort(scores, descending=True, stable=True)
        ids = order[..., : self.experts_per_token]
        weights = jnp.take_along_axis(scores, ids, axis=-1)
        return weights, ids
```

You can check just the router with Linen's `method` argument. This
bypasses `MoE.__call__()`, so pass any arguments your router reads
directly to `apply()`. This example only uses `x`.
Use an identity matrix for the router weights so the four numbers in
our token become the four logits. The largest is 2 at expert 2.
The next is 0 at expert 0.

```python
config = build(*SigmoidMoE.gather())
config.architecture.n_embd = 4
config.architecture.moe.n_experts = 4
config.architecture.moe.n_experts_per_token = 2

# One sequence with one token and four features.
token = jnp.array([[[0., -2., 2., -1.]]])
variables = {"params": {"router": {"kernel": jnp.eye(4)}}}

with configuration(config):
    layer = configure(SigmoidMoE)
    weights, ids = layer.apply(variables, token, method=layer.route)

# Read the first token of the first sequence.
print(ids[0, 0])      # [2 0]
print(weights[0, 0])  # [0.880797 0.5]
```

To try this on a full batch, substitute `SigmoidMoE` for `GatedMoE`
in the [layer example](layer.md#example) when you build the configuration
and create the layer.

## Change the network that produces the logits

The default router is a linear projection without a bias. To learn a
bias for every expert, copy that projection and change just one setting.
This keeps the initializer and the configured precision.

```python
from theseus.model.moe import MoE


class BiasedRouterMoE(MoE):
    def setup_router(self):
        return super().setup_router().copy(use_bias=True)
```

This bias affects the probabilities and receives gradients. For a bias
that changes only which experts win, see
[load balancing](training.md#balance-the-next-batch).

## Padding and repeated choices

- A repeated ID contributes once per occurrence. A choice with weight
  zero still runs the expert and counts toward its load.
- Use `padding_mask` on the layer to exclude a token. Every real choice
  needs a valid ID. An out-of-range ID, including `-1`, gives undefined
  behavior even when its weight is zero.
- The router receives a zero vector at every padded position. It scores
  all positions before the layer discards the padding choices. Keep scores
  and derivatives finite at zero. For example, a square root at zero can
  give a `NaN` gradient even after masking.

If scores nearly tie, a small rounding difference can change which
experts run. Compare the IDs first when debugging differences between
devices. The [training guide](training.md) shows how to count assignments
over a whole step.
