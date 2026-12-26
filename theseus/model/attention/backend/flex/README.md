# theseus flex attention

Hi so i famously do **not** know how to do kernel engineering. "so jack, how did you do the kernel here?" well I didn't, gpt 6.3 astra did. My hands made some motions that were systems-optimisation shaped and then it did some stuff that i don't fully grok but seems legit. here's my uneducated opinion of what's going on

## shut up and take my money
ok. $100 please.

```python
import jax
import jax.numpy as jnp

from theseus.config import build, configuration, configure
from theseus.model.attention.backend import FlexAttention
from theseus.model.attention.mask import Causal

# Each of q, k and v has shape [batch, tokens, heads, features].
q, k, v = jax.random.normal(jax.random.key(0), (3, 1, 256, 4, 64), jnp.bfloat16)

with configuration(build(FlexAttention, Causal)):
    attn = configure(FlexAttention)
    mask = configure(Causal)
    o = attn(q, k, v, mask=mask)
```

## explanation

**in case you are wondering "wait isn't this PyTorch FlexAttention" why yes it is its in the damn name but this ain't pytorch is it**

### related work
FA and friends works roughly by 3 things:

1. tiling q and k and do a chunk at a time so less memory yay
2. [rolling softmax](https://arxiv.org/pdf/1805.02867), softmax, but roll roll roll roll roll, so then tiling can be mapreduced
3. some shenangians about timing that I didn't quite understand but boils down to it seems longest processing time first... I guess processing the longest unmasked parts first?

And naively it (well at least cuDNN's implementation anyways, which may or may not be FA? not sure) works somewhat decently well for things like causal attention.

### problem statement
And then the good people of longformer had to make our lives ~~hard~~ better by making [sliding window attention](https://arxiv.org/abs/2004.05150) which is nice and all but its attention mask is like

```
[ 1 0 0 0 0 ]
[ 1 1 0 0 0 ]
[ 0 1 1 0 0 ]
[ 0 0 1 1 0 ]
[ 0 0 0 1 1 ]
```

which is a bit goofed. Turns out, cuDNN doesn't do as hot on this (go figure). And since this is Theseus we have to be a bit more ***extra*** and ask well what if the attention mask was more like


```
[ 0 0 0 0 0 ]
[ 0 1 0 0 1 ]
[ 0 1 1 0 0 ]
[ 0 0 1 1 0 ]
[ 0 0 0 1 1 ]
```

since idk you like punishment and also left padding? cuDNN suffers. But we shaldn't!

### methods

#### mask materialisation
So remember that FA is nice because it does the cheeky thing of using less memory by tiling right? so what if we also tiled the attention mask?

And then for each tile we will "summarize" it as one of two situtations: 0 - all zeros (no attention here), 1 - not that (some attention here).

```
                key j                          key tile
             01   23   45                       0  1  2
           +----+----+----+                   +---------
         0 | 00 | 00 | 00 |                 0 | 0  0  0
         1 | 00 | 00 | 00 |                   |
           +----+----+----+                   |
 query i 2 | 10 | 00 | 01 |      query tile 1 | 1  0  1
         3 | 01 | 00 | 00 |                   |
           +----+----+----+                   |
         4 | 00 | 11 | 00 |                 2 | 0  1  0
         5 | 00 | 10 | 00 |
           +----+----+----+
```

So first you'll notice that if you set the sizes of this correctly the right hand matrix is compute-once and much smaller to store and reuse especially for pretraining.

And then we flatten the thing in the right into a cheeky list and then run a ~~for loop~~ (sorry akhem stick them into warpgroups).

#### mask utilisation
Then we ask "well where's the next tile? yk how you make a sparce matrix multiply? we stick all tile numbers of nonempty cells into a big ol lit and then make another list of where the next tile starts.

so then we O(n) throug this list.

**if you are using causal/sliding window attention**, we can even do the above analyrically, which we do.

#### mask utilisation (fr)
and then just FA the crap out of the tiles. except we don't even do LPT (well other than just like launch the longest sequence first)? and it works fineish?

#### multiplication
Chatty implemented a set of forward kernels and two sets of backward kernels:

##### forwards
Standard MMA kernels that does the qk multiplication in a tile fr, specializing using Blackwell or Hopper MMAs.

##### backwards
Two sets

- *mosaic*: using the Pallas Mosaic engine, a nice multiply-accumulate kernel; this one uses Blackwell/Hopper specialisations as needed
- *triton*: so that we can run on Adas, GB10s, and so on and still be goodish. It even runs on CPU since wut.

#### the flex attention part of flex attention 
yk how torch FlexAttention has a thing where you can do stuff to the qk scores (differentiable!) and then somehow its fused into the kernel? Well we gotta have that too. Consider Linear Biases

```python
from typing import Any

from theseus.config import field
from theseus.model.attention.modifier import Modifier


class ALiBi(Modifier):
    """Penalize distant keys at a different rate on each head."""

    n_head: int = field("architecture/n_head", kw_only=True)

    def __call__(
        self,
        scores: jax.Array,
        i: jax.Array,
        j: jax.Array,
        head: jax.Array,
        modifications: Any = None,
    ) -> jax.Array:
        count = 1 << (self.n_head.bit_length() - 1)
        rank = jnp.where(head < count, head + 1.0, head - count + 0.5)
        slope = jnp.exp2((-8.0 / count) * rank)
        return scores - slope * jnp.abs(i - j)


cfg = build(FlexAttention, ALiBi)
cfg.architecture.n_head = q.shape[2]
with configuration(cfg):
    modifier = configure(ALiBi)
    o = attn(q, k, v, mask=mask, modifier=modifier)
```

Nice. You can see that we hand you a scores matrix, an i, and a j, and you are responsible for doing modifications. A few things: your modifications should only affect slot i,j, one at each slot. this is important or it will have **SILENT INCORRECTNESSS**

And also, to make the gremlins happy (i.e., so the elves described below in `other optimisations` know to 


#### other optimizations

- sort relavent heads next to each other, so the relavent k and v can be gotten once and then various qs come in and they go "wowweee my k and v and hot in cache"
- use WGMMA from Hoppers or whatever the heck `tcgen05_mma` is for Blackwells
- similar backward kernel
- **prefetch**: when you are doing a row for a query, prefet the next keys. double buffer values being accumulated so that you can finish the last row and not screw up anythnig

## brass tax

~~shots! shots! shots!!~~ numbers! numbers! numbers!! tldr: for the most part cuDNN wins by a smidge except for if you use ANY of our features like masking and padding above then in which case we mostly win.

| Arm        | What is it?                                         |
|------------|-----------------------------------------------------|
| Causal     | Query reads itself and earlier tokens               |
| Window 128 | Query reads itself and up to 127 earlier tokens     |
| BERT       | Query reads tokens on either side, including itself |
| ALiBi      | The scaling thing above                             |

**beware**: sizes of these models are designed to make MFUs look juicy. They are chonky bois. The point is to test the kernel ("hey jack why such a chonky boi for kernel testing" because if improvements show up in these cases than hopefully damn well they will in longer cases, this misses a table on exteremly long sequences but that's because I haven't gotten to SP/DeepSpeed Ulysses yet and I'll come back when I do, if you want a throughput number then just look at "Just the attention kernel"), not saying you should configure a model this way. 

| Model | Layers |  Width | Heads | Head width | Vocabulary |
|-------|-------:|-------:|------:|-----------:|-----------:|
| 7.20B |      5 | 10,752 |    84 |        128 |     24,576 |
| 6.98B |      2 | 16,384 |   128 |        128 |     32,768 |

Training cells give **median step time / model FLOPs utilization (MFU)** after warmup. BF16, 2,048. MFU math includes padding.

### Blackwells

**Setup**: Google Cloud A4, one B200 per run except the last two rows, which used all eight. We warmed up for four steps and timed eleven.

| Arm                                      | Batch |                cuDNN |                 Flex |
|------------------------------------------|------:|---------------------:|---------------------:|
| Causal                                   |     8 |   603.59 ms / 53.71% |   611.34 ms / 53.03% |
| Causal, left padding                     |     8 |   705.74 ms / 45.94% |   620.05 ms / 52.29% |
| Causal, left padding + ALiBi             |     8 |   760.93 ms / 42.61% |   642.04 ms / 50.50% |
| BERT, left padding                       |     8 |   737.24 ms / 43.98% |   656.87 ms / 49.36% |
| BERT, left padding + ALiBi               |     8 |   758.09 ms / 42.77% |   671.55 ms / 48.28% |
| 6.98B causal, left padding + ALiBi       |    16 | 1,337.33 ms / 46.48% | 1,201.85 ms / 51.72% |
| 6.98B window 128, 8,192 tokens           |     4 | 1,144.66 ms / 57.38% | 1,139.58 ms / 57.63% |
| FSDP4 × TP2 causal, left padding         |    64 |   837.53 ms / 38.71% |   744.76 ms / 43.53% |
| FSDP4 × TP2 causal, left padding + ALiBi |    64 |   876.48 ms / 36.99% |   767.11 ms / 42.26% |

### Hoppers

**Setup**: San Francisco Compute, eight H100s per host. The 16-GPU runs used GPUDirect RDMA between two hosts.

| Arm                                  | Batch |                cuDNN |                 Flex |
|--------------------------------------|------:|---------------------:|---------------------:|
| DP8 causal                           |    64 | 1,248.72 ms / 59.04% | 1,243.43 ms / 59.29% |
| DP16 causal                          |   128 | 1,261.84 ms / 58.43% | 1,264.74 ms / 58.29% |
| DP16 causal + ALiBi                  |   128 | 1,294.48 ms / 56.95% | 1,263.93 ms / 58.33% |
| FSDP16 causal                        |    96 |   962.42 ms / 57.45% |   967.10 ms / 57.17% |
| DP8 BERT, left padding               |    40 |   843.95 ms / 54.60% |   823.00 ms / 55.99% |
| FSDP8 × TP2 window 128, left padding |    64 |   737.62 ms / 49.97% |   717.26 ms / 51.39% |

### Adas

**Setup**: One L40, one sequence, ALiBi on every row. Just the forward pass timings.

| Arm                      |     cuDNN |      Flex |
|--------------------------|----------:|----------:|
| Causal                   | 293.32 ms | 288.71 ms |
| Causal, left padding     | 302.32 ms | 290.72 ms |
| Window 128, left padding | 298.55 ms | 291.00 ms |
| BERT, left padding       | 306.61 ms | 296.89 ms |

the point is that it works.

### Just the attention kernel

One GPU, six sequences, BF16, forward and backward together.

| GPU and mask              |    cuDNN |    Flex |
|---------------------------|---------:|--------:|
| B200 causal               |  2.22 ms | 3.61 ms |
| B200 causal, left padding | 17.98 ms | 4.89 ms |
| H100 causal               |  4.73 ms | 4.50 ms |
| H100 full                 |  7.70 ms | 8.07 ms |
| H100 window 128           |  2.37 ms | 1.68 ms |

#### Causal attention up to 32K tokens on one H100 NVL

The tables here show the original Flex (Mosaic) kernel. The default is
now Flex (FA). At 8,192 tokens it took 2.272 ms and 193.5 MiB, compared
with 3.197 ms and 129.0 MiB for Mosaic. See [`dwim.py`](../../dwim.py)
for the current timings, memory and backend choices.

One BF16 sequence, 16 heads, 128 features per head. No padding or dropout.
We timed forward and backward together, starting from Q, K and V.
We ran `backend="cudnn"` and `backend="flex"` explicitly. Flex used Mosaic.
`+ graph` means XLA replayed both passes using a CUDA graph.

**Median time in ms (lower is better)** over 21 runs after warmup.
We discarded timings when another GPU client was detected.

| Tokens |  cuDNN |   Flex | cuDNN + graph | Flex + graph |
|-------:|-------:|-------:|--------------:|-------------:|
|  1,024 |  0.250 |  0.219 |         0.266 |        0.213 |
|  4,096 |  0.891 |  0.982 |         0.898 |        0.985 |
|  8,192 |  2.787 |  3.197 |         2.737 |        3.161 |
| 16,384 |  9.566 | 11.052 |         9.597 |       11.083 |
| 32,768 | 36.954 | 44.522 |        36.997 |       44.294 |

**Peak additional GPU memory in MiB (lower is better)** includes the output
and gradients. We loaded Q, K, V and the incoming gradient before measuring.
JAX memory preallocation was off. Graph replay gave the same peaks.

| Tokens | cuDNN |  Flex |
|-------:|------:|------:|
|  1,024 |  24.1 |  16.1 |
|  4,096 |  96.5 |  64.5 |
|  8,192 | 193.0 | 129.0 |
| 16,384 | 386.0 | 260.0 |
| 32,768 | 772.0 | 520.0 |

See [the full comparison in `dwim.py`](../../dwim.py) for Megatron timings and memory.
