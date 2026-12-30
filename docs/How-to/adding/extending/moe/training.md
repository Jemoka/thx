# Train a Mixture of Experts

The [router](router.md) keeps picking the same two experts. How can
you tell how often that happens? And what can you do about it?

| Goal | What to use |
| --- | --- |
| See how busy each expert is | [Assignment counts](#count-assignments-during-training) |
| Favor less busy experts on the next step | [A selection bias](#balance-the-next-batch) |
| Train the router with an extra objective | [A named loss](#add-a-router-loss) |

## Count assignments during training

Run the [layer example](layer.md#example) first. It creates a `GatedMoE`
with four experts. Two real tokens each choose two experts and the last
position is padding. Apply the same layer in training mode and ask Linen
for the `aux` collection alongside the answers.

```python
with configuration(config):
    answers, reports = layer.apply(
        variables,
        tokens,
        padding_mask=keep,
        deterministic=False,
        rngs={"dropout": jax.random.key(1)},
        mutable=["aux"],
    )

(counts,) = reports["aux"]["expert_counts"]
settings = config.architecture.moe
assert counts.shape == (settings.n_experts,)
assert counts.sum() == keep.sum() * settings.n_experts_per_token
print(counts)
```

The vector has four entries because there are four experts. Its sum is
also four because two real tokens each choose two experts. For example,
`[0, 2, 2, 0]` means both tokens chose experts 1 and 2. Padding contributes
zero. Each choice counts, even a repeated choice or one with zero weight.

Why a tuple? A model can call the same layer twice. Linen keeps one count
vector for each call. The [trainer](../trainer.md#extend-step-metadata)
requests `aux` automatically and stacks each call's counts into an array
of shape `[microbatches, experts]`. This keeps the whole step available
to `train_step()`. Ordinary logging scalars describe only the last
microbatch.

## Balance the next batch

A selection bias gives each expert a small advantage or disadvantage
when the router picks winners. The trainer adds up every call and
microbatch for each layer and adjusts its biases **once per optimizer
step**.

| Assignments | Expert 0 | Expert 1 | Expert 2 | Expert 3 |
| --- | ---: | ---: | ---: | ---: |
| First microbatch | 4 | 1 | 2 | 1 |
| Second microbatch | 0 | 2 | 1 | 1 |
| Total | 4 | 3 | 3 | 2 |
| Change at a rate of 0.001 | −0.001 | 0 | 0 | +0.001 |

The average is three assignments per expert. Expert 0 received four,
so the trainer lowers its bias. Expert 3 received two, so the trainer
raises its bias. Looking only at the last microbatch would have favored
expert 0.

What if the assignments don't divide evenly? With 22 assignments and
seven experts, the average lies between three and four. The trainer
uses the exact average. An expert with three assignments gets a higher
bias and one with four gets a lower bias. An empty step leaves every
bias unchanged.

The total number of assignments to a layer in one step must fit in a
signed 32-bit integer. Count all choices across all experts, calls and
microbatches. Above 2,147,483,647 assignments the sum can overflow and
the bias update is undefined.

### Give the router a selection bias

Store one bias per expert. Add it when ranking the experts. Use the
original scores to weight their answers, so giving an expert another
chance doesn't also amplify its output. The trainer updates the bias
from the counts, so stop its gradient with `jax.lax.stop_gradient`.

```python
import jax
import jax.numpy as jnp
from flax import linen as nn

from theseus.model.moe import MoE


class AdaptiveMoE(MoE):
    def setup(self):
        super().setup()
        self.selection_bias = self.param(
            "selection_bias",
            nn.initializers.zeros,
            (self.num_experts,),
            jnp.float32,
        )

    def route(self, x, **kwargs):
        logits = self.router(x).astype(jnp.float32)
        scores = jax.nn.softmax(logits, axis=-1)
        priority = scores + jax.lax.stop_gradient(self.selection_bias)
        order = jnp.argsort(priority, descending=True, stable=True)
        ids = order[..., : self.experts_per_token]
        weights = jnp.take_along_axis(scores, ids, axis=-1)
        return weights, ids
```

The inherited `__call__()` already reports `expert_counts`. The trainer
finds `selection_bias` under the same layer name in `TrainState.params`.
It starts from the bias at the beginning of the step, so weight decay
cannot change it. The adjustment runs in float32. Storing the bias at
lower precision can round away a small adjustment. Layers that report
only counts, including the base `MoE`, keep their usual optimizer updates.

### Choose the trainer

Use [`LoadBalancingTrainer`](../../../../Reference/training/moe.md) in
your [trainer declaration](../trainer.md#choose-components). Import it
and `LoadBalancingTrainerConfig` from `theseus.training.moe`. For a model
named `MyModel`, inherit from
`LoadBalancingTrainer[LoadBalancingTrainerConfig, MyModel]`.

The trainer already sets `CONFIG = LoadBalancingTrainerConfig`. Remove
any old `CONFIG = BaseTrainerConfig` line. If you need extra settings,
extend `LoadBalancingTrainerConfig` and use your subclass in both the
declaration and `CONFIG`.

`architecture.moe.selection_bias_update_rate` controls how far to move
each bias. The same rate applies to every layer. The default is `0.001`.
Set it to zero to freeze the biases. The training loop passes the rate
automatically. If you call `trainer.train_step()` directly, pass
`selection_bias_update_rate=trainer.args.selection_bias_update_rate`.

If your model requires this trainer, return `LoadBalancingTrainer` from
the top-level model's [`affinity` property](../../../../Reference/model/module.md).
The trainer checks the top-level model when it starts. It doesn't
check the individual layers.

## Add a router loss

Counts tell you which experts won. To train the router through gradients,
use a differentiable quantity such as its weights or scores. For example,
give the mean squared weight of the default router a coefficient of
`0.01` in the loss.

```python
import jax.numpy as jnp
from theseus.model.moe import MoE


class RegularizedMoE(MoE):
    def route(self, x, **kwargs):
        choices = super().route(x, **kwargs)
        if self.is_mutable_collection("aux") and not self.is_initializing():
            kernel = self.router.get_variable("params", "kernel")
            penalty = 0.01 * jnp.mean(jnp.square(kernel.astype(jnp.float32)))
            self.sow("aux", "loss", {"router": penalty})
        return choices
```

The base trainer adds this scalar to the main loss before computing
gradients. Returning the penalty as part of the model's loss as well
would count it twice. The trainer sums contributions named `router`
across calls and layers, then averages across microbatches. It logs
`train/loss/router` alongside `train/loss/main` and the total
`train/loss`. Validation uses the main loss alone.

This penalty depends only on the router weights. It applies once per
call, even on an all-padding batch. For a penalty on scores that
excludes padded tokens, see
[Add a loss from a layer](../trainer.md#add-a-loss-from-a-layer).
