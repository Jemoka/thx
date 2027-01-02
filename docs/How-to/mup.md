# Transfer training settings to a different model shape

Use trusted execution files. Even `--groups` and `--dry-run` load job definitions
and trace model code. Start with a tuned proxy and a fresh training target.
This example doubles the model width, changes the depth from four to six
and grows the MLP from 1024 to 1536 features.

```bash
theseus configure gpt/train/pretrain proxy.yaml architecture.n_embd=256 \
  architecture.n_head=4 architecture.n_layers=4 architecture.intermediate_size=1024 \
  optimization.lr=0.003
theseus configure proxy.yaml target.yaml architecture.n_embd=512 \
  architecture.n_head=8 architecture.n_layers=6 architecture.intermediate_size=1536
theseus mup proxy.yaml --groups
theseus mup proxy.yaml target.yaml --dry-run
theseus mup proxy.yaml target.yaml train.yaml
```

`--groups` lists the shapes and controls for the parameters actually present.
`--dry-run` prints the generated configuration. The last command writes a
standalone execution with its own ID. It keeps the target's shape, dataset,
token budget, schedule settings, placement and optimizer options. The proxy
supplies the base learning rate, initialization and learning rate multipliers,
and activation scales.

For AdamW the input width of the up projection doubles, so its multiplier is
`256 / 512 = 0.5`. The down projection reads the MLP features, so it gets
`1024 / 1536 = 2/3`. The corresponding initialization multipliers are
`sqrt(0.5)` and `sqrt(2/3)` times the proxy values. The target's layers
already account for depth in their own initializers.
Head width stays at 64 and the query scale stays fixed.
The residual scale changes by `4/6`. The model halves the hidden states before
the vocabulary projection. Input embeddings keep their original scale.

## Choose compatible runs

Use one training step per execution. Both jobs must declare the same model,
optimizer and schedule. Jobs using the standard pretraining forward pass and
schedule builder can vary their data without requiring a new recipe. Choose
a fresh target because checkpoint restoration keeps the saved weights.

For evaluation, keep the saved architecture and
`optimization.parameterization.activation_scale`. Changing these scales
changes the logits even with the same weights. In Quick, select the checkpoint
before building the job. If you supply a full execution config, its values
override the checkpoint settings.

Causal GPT supports automatic transfer with AdamW or Muon. Keep Muon's own branch
multipliers fixed when comparing shapes. The generated group adjustments
compose with them.


The target still sets optimizer epsilon, weight decay, clipping and the training budget.
These rules give starting points for tuning. Compare loss and
activation scales on the shapes and workloads you intend to train.

In a notebook, use a Quick session `q` with a supported GPT pretraining job.
Each `spec()` takes an independent snapshot. Use the trainer's model and optimizer
to select the scaling rules.

```python
from theseus.training.parameterization.mup import MuP

proxy = q.spec()
q.config.architecture.n_embd *= 2
target = q.spec()

(trainer,) = proxy.jobs
rule = MuP(optimizer=trainer.OPTIMIZER, model=trainer.MODEL)
cfg = rule.transfer(proxy.config, target.config)
```

## Set groups directly

The schedule reads `optimization.lr`. To adjust a group, set its multiplier
under `optimization.parameterization`. The same settings work with or without
`theseus mup`.

```yaml
config:
  optimization:
    lr: 0.003
    parameterization:
      lr_multipliers:
        mlp_up: 0.5
        norm: 0.0
      initialization_multipliers:
        mlp_up: 0.75
      activation_scale:
        readout: 0.5
        residual: 0.75
        query: 1.0
```

At a scheduled rate of 0.003, the up projection uses 0.0015. Each multiplier
scales the final update, including weight decay. Zero freezes the weights
while the optimizer continues to update its moments. Omitted groups use one.
Set `optimization.parameterization.lr_multipliers={}` to clear all learning rate multipliers.

`initialization_multipliers` scales the values each initializer produces.
In this example, an up projection with standard deviation 0.02 starts at
0.015. A projection in the same group with standard deviation 0.04 starts
at 0.03. An initializer that produces zeros still produces zeros. Restoring
a checkpoint keeps its saved weights.

If an older config sets absolute standard deviations in `initialization`,
divide each value by the layer's base standard deviation and put the result
in `initialization_multipliers`. For instance, replace `initialization.mlp_up:
0.015` with `initialization_multipliers.mlp_up: 0.75` when the base is 0.02.
If the base depends on depth, use the depth of the model you tuned.
Configs with no initialization overrides need no changes.

Both maps default to one for each group. The trainer rejects a non-default
multiplier if no parameter in the model uses its group. Use
`theseus mup proxy.yaml --groups` to check the groups on a configured model.
You can tune multipliers by hand on models such as Qwen and Llama even when
automatic transfer has no recipe for their architecture.

The following activation scales default to one.

| Setting | What it multiplies |
| --- | --- |
| `readout` | Hidden states before the vocabulary projection |
| `residual` | Each branch output before adding it to the residual stream |
| `query` | Query heads after preprocessing in dot-product attention |

In a mixed stack like Qwen 3.5, `query` affects only dot-product attention.
The linear attention layers still use the residual scale. A tied vocabulary
projection shares the `token_embedding` weights. The `readout` activation
scale changes its logits without changing the input embeddings.

## Annotate a layer

```python
from flax import linen as nn
from theseus.model.parameterization import ParameterGroup, parameterization

kernel_init = parameterization(
    nn.initializers.normal(0.02), axes=sharding_axes, group=ParameterGroup.MLP_UP
)
bias_init = parameterization(nn.initializers.zeros, group=ParameterGroup.BIAS)
```

Pass the layer's ordinary Flax initializer as the first argument. For example,
RMSNorm can store either a gain initialized to one or an offset initialized to
zero. Both use `ParameterGroup.NORM`. A multiplier acts on the stored parameter,
so an offset of zero stays zero. To leave a weight ungrouped, use its Flax
initializer directly.

For standalone layers, include `ParametrizationConfig` from
`theseus.model.parameterization` in `build()`. Keep `configuration(cfg)`
active during initialization and application to use the configured multipliers.
The enum value is the YAML group name. Use `mlp_up` and `mlp_down` for projections whose input widths can change independently.

The trainer applies the multipliers automatically. To use AdamW directly
in Optax, continue with the Quick example above.

```python
import jax
import optax

from theseus.config import configuration, configure
from theseus.training.parameterization import Parameterizer

tokens = jax.ShapeDtypeStruct((1, cfg.architecture.block_size), jax.numpy.int32)
with configuration(cfg):
    model = configure(trainer.MODEL)
    parameterizer = configure(Parameterizer)
    parameters = parameterizer.bind(model, tokens)
    tx = parameterizer.scale(optax.adamw(cfg.optimization.lr), parameters)
```

Use a local `StrEnum` for new groups. Manual rates work with any optimizer
that returns updates matching the parameter tree. For a custom transfer rule,
override `MuP.scale` and call `super().scale` for unchanged groups.

```python
rule = MyRule(optimizer=trainer.OPTIMIZER, model=MyGPT)
config = rule.transfer(proxy.config, target.config)
```

Inheriting GPT's readout, block and attention core preserves their activation
scales. Replacing an entire operation also replaces its scaling behavior.
