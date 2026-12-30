# theseus MoEX

![will it MoE](../../../docs/assets/moe.png)

> [Ice cream, will it MoE?](https://www.youtube.com/watch?v=bhdZmR0CJJo)

(the answer is probably yes)

## History
There's this show called Good Mythical Morning which asks "will it ___" for a bunch of things by forcing them into the shape of other things. Like taking bacon and go "will it ice cream." I watched the show and asked: "this MLP, will it MoE"?

This is not how MoEs are supposed to work[^1]. For one, when you do a permute and multiply (the first thing is supposed to be in the MoE, the second thing is the first matrix of your MLP) across communication boundaries and expect expert parallelism to work, the answer is usual "go make some kernels".

But I refuse to believe people when they say things so instead I say yes buddy it will MoE. Turns out this required novel ML compilers research so we do that too.

[^1]: friends tell me; they also tell me to go to bed

## MoE It

You've got an MLP? Great. Me too! MoE it.

Override `setup_experts()` and pass its class to `make_experts_with()`. Here's how to do it with [`LlamaMLP`](../layers/mlp.py).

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

## Extension Points
Below!

```python
from theseus.model.moe import MoE
from theseus.model.layers.somewhere import YourMLP


class YourMoE(MoE):
    """Override just the methods you need."""

    @classmethod
    def components(cls):
        """Tell Theseus which settings to include in the configuration.

        Returns:
            The list of module classes to configure, including your MLP.
        """
        return [YourMLP]

    def setup_experts(self):
        """Choose the MLP each expert runs.

        Pass the class to make_experts_with(). Its __call__() takes
        one token vector and the deterministic keyword and returns
        a vector of the same width.

        Returns:
            One module that runs all the experts, each with its own weights.
        """
        return self.make_experts_with(YourMLP)

    def setup_router(self):
        """Build the layer that scores experts for each token.

        Returns:
            A module that maps a token vector to one score per expert.
        """
        return super().setup_router()

    def route(self, x):
        """Choose experts and decide how much each answer contributes.

        Args:
            x: Token vectors with shape [batch, length, width].

        Returns:
            A pair (weights, expert_ids). Both have shape
            [batch, length, experts_per_token]. Each weight goes
            with the expert ID in the same position. IDs run from
            0 through num_experts - 1 across the whole layer.
        """
        return super().route(x)
```

## How?
Don't ask (me anyways. ask your agent).

<!-- --8<-- [start:numbers] -->
## Numbers

One BF16 MoE layer. Eight sequences of 2,048 tokens, one per device.
We split 128 experts across eight devices (EP8), so each device held 16.
Top-2 sends each token to two experts. Top-8 sends it to eight. No tokens
or choices were dropped.

**Median time in ms (lower is better)** over 101 synchronized calls
after 15 warmups. Each cell shows **forward / forward + backward**.
We timed the layer from routing through combining the answers.
Backward includes gradients for the inputs, router and expert weights.
We left out the optimizer step.

We wrapped ejKernel's local feed-forward kernel with an all-gather and
a reduce-scatter for expert parallelism.

### Hoppers

Eight H100s per host. MoEX used Triton. Megatron Core and ejKernel ran on
a separate H100 host with the same inputs. Megatron Core used eager PyTorch,
Transformer Engine grouped experts, all-to-all dispatch, fused top-k
routing and fused token permutation. ejKernel used XLA with 8,192-row windows.

| Experts       | Width | Hidden | Megatron Core |      ejKernel |        MoEX |
|---------------|------:|-------:|--------------:|--------------:|------------:|
| GELU, top-2   | 1,024 |  4,096 |   3.03 / 6.87 |  4.18 / 27.10 | 0.97 / 2.14 |
| SwiGLU, top-2 | 1,024 |  4,096 |   2.98 / 6.70 |  5.36 / 34.89 | 1.08 / 2.63 |
| SwiGLU, top-8 | 2,048 |    768 |   3.16 / 7.11 | 10.09 / 74.18 | 1.84 / 4.48 |

### TPU v6e

All three implementations ran on the same eight chips across two hosts.
For each call we recorded the time of the slower host.
Marin used ragged all-to-all with extra rounds for overflow. We measured
its gated projection only for SwiGLU. ejKernel used Pallas with 5,120-row
windows for top-2 and 17,408 for top-8. MoEX sent one row per choice
directly to the expert and reused that row on the sender for the answer.

| Experts       | Width | Hidden |        Marin |     ejKernel |        MoEX |
|---------------|------:|-------:|-------------:|-------------:|------------:|
| GELU, top-2   | 1,024 |  4,096 |            — |  1.96 / 6.06 | 1.14 / 3.14 |
| SwiGLU, top-2 | 1,024 |  4,096 |  2.15 / 5.78 |  2.18 / 6.36 | 1.34 / 4.10 |
| SwiGLU, top-8 | 2,048 |    768 | 4.67 / 11.10 | 4.16 / 10.77 | 3.60 / 8.27 |

On SwiGLU top-8, forward and backward together took 23% less time than
ejKernel and 25% less than Marin. We tuned and measured on one allocation.
The results cover these three layer shapes.

### Memory

**Peak JAX allocation in MiB per H100** for MoEX. We took the highest
reading across eight GPUs. The GELU forward pass didn't exceed an earlier
peak, so we couldn't isolate its allocation.

| Experts       | Forward | Forward + backward |
|---------------|--------:|-------------------:|
| GELU, top-2   |       — |             869.90 |
| SwiGLU, top-2 |  516.25 |             900.52 |
| SwiGLU, top-8 |  448.50 |             753.96 |

**XLA temporary buffers in MiB per device.** XLA reserves this space in
addition to the inputs, outputs and gradients it returns. Megatron uses
PyTorch's allocator, so it has no corresponding XLA estimate.

On H100 we measured forward and backward together. The timed runs predate
the change to accumulate a busy expert's weight gradients in FP32. The
last column shows the updated layer compiled offline for H100 with a
runtime padding mask. We have no new H100 timings for that change.

| Experts       | ejKernel | MoEX, timed run | MoEX, recompiled |
|---------------|---------:|----------------:|-----------------:|
| GELU, top-2   | 3,440.50 |          104.69 |           104.71 |
| SwiGLU, top-2 | 4,320.50 |          113.05 |           121.08 |
| SwiGLU, top-8 | 2,149.71 |          360.94 |           361.00 |

On TPU v6e each cell shows **forward / forward + backward**. These are
compiler estimates for the same calls as the timing table above.

| Experts       |           Marin |        ejKernel |            MoEX |
|---------------|----------------:|----------------:|----------------:|
| GELU, top-2   |               — | 257.55 / 729.48 |   2.72 / 114.08 |
| SwiGLU, top-2 | 270.09 / 613.14 | 273.55 / 470.85 |  36.17 / 136.14 |
| SwiGLU, top-8 | 217.87 / 829.35 | 668.75 / 712.47 | 200.27 / 613.42 |
<!-- --8<-- [end:numbers] -->
