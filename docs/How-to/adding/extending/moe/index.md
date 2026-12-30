# theseus MoEX

???+ warning "Coming Soon"
    Heyoooo so I ran out of time writing docs as I have to do actual machine learning. I'll eventually catch this up but as of right now here's my friend `gpt-6-astra` who will do the talking.

---

![will it MoE](../../../../assets/moe.png)

> [Ice cream, will it MoE?](https://www.youtube.com/watch?v=bhdZmR0CJJo)

(the answer is probably yes)

## History
There's this show called Good Mythical Morning which asks "will it ___" for a bunch of things by forcing them into the shape of other things. Like taking bacon and go "will it ice cream." I watched the show and asked: "this MLP, will it MoE"?

This is not how MoEs are supposed to work[^1]. For one, when you do a permute and multiply (the first thing is supposed to be in the MoE, the second thing is the first matrix of your MLP) across communication boundaries and expect expert parallelism to work, the answer is usual "go make some kernels".

But I refuse to believe people when they say things so instead I say yes buddy it will MoE. Turns out this required novel ML compilers research so we do that too.

[^1]: friends tell me; they also tell me to go to bed

## MoE It

You've got an MLP? Great. Me too! MoE it.

Override `setup_experts()` and pass its class to `make_experts_with()`. Here's how to do it with [`LlamaMLP`](../../../../Reference/model/layers/mlp.md).

```python
from theseus.model.moe import MoE
from theseus.model.layers.mlp import LlamaMLP


class LlamaMoE(MoE):
    @classmethod
    def components(cls):
        return [LlamaMLP]

    def setup_experts(self):
        return self.make_experts_with(LlamaMLP)
```

Nice. LlamaMLP, it do be MoE.

## What did that change?

Each expert runs the same `LlamaMLP` code with its own weights. A router
chooses which experts run for each token and how much of each answer to
keep. The [layer](layer.md) adds those answers together. It keeps every
choice, even when all the tokens choose the same expert. That's what
**dropless** means.

`components()` tells the configuration system which classes to visit.
`setup_experts()` creates the experts. To try this with your own MLP,
replace `LlamaMLP` in both places.

## What do you want to change?

| Guide | What you'll do |
|---|---|
| [Layer](layer.md#example) | Run a complete example with padding, then put the layer in a transformer block. |
| [Expert](expert.md) | Change the computation for one token and give each expert its own parameters. |
| [Router](router.md) | Score experts, choose their IDs and set the weights for their answers. |
| [Training](training.md) | Count assignments, add a router loss or update a selection bias once per step. |
| [Expert parallelism](parallelism.md) | Follow a token across devices and check whether the hidden activations stay with the expert. |
| [Performance](parallelism.md#numbers) | Compare latency and memory for 128 experts on eight H100 GPUs or eight TPU v6e chips. |

See the [MoE reference](../../../../Reference/model/moe/base.md) for the method signatures.
