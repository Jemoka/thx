# Run Experts on Multiple Devices

An **expert owner** is the device that holds an expert's weights.
A **sender** starts with a batch of tokens. A device can do both jobs.
With expert parallelism (EP), a token may need an expert on another device.

## Follow one token

Suppose you have eight experts on two devices. One owns experts 0 through 3.
The other owns experts 4 through 7. A token on the first device chooses
experts 4 and 6 with weights 0.6 and 0.3.

When FlexTape can run both projections on the owner, it keeps both hidden
vectors there. The devices have two ways to get the same weighted answer.

| Step | GPU | TPU |
|---|---|---|
| Send | Send the token once, along with both choices and their weights. | Write one copy into expert 4's rows and one into expert 6's rows. Keep the weights on the sender. |
| Compute | Each expert reads the same token. | Each expert reads its own consecutive rows. |
| Return | The owner weights the two answers and sends their sum back. | Each answer replaces its input in the sender's buffer. The sender weights and adds them. |

Either way, the result is 0.6 times expert 4's answer plus 0.3 times
expert 6's answer. On GPU, sharing a token saves network traffic. On TPU,
sending an extra copy here avoids rearranging the rows before multiplying.
Both devices can send all their rows in one transfer and return the answers
in another. The order of rounding can change the last few bits of the sum.

An owner has a limited amount of space for incoming tokens. If everyone
chooses the same expert, it reuses that space over several rounds.
A busy expert can take longer. Every choice still contributes.
The backward pass recomputes the extra rounds. An expert with no choices
gets a zero gradient from the token outputs.

To try both layouts, run the [two-device example](../../../../Reference/model/moe/kernels/exchange/index.md).
It uses the same [projection](../../../../Reference/model/moe/kernels/exchange/base.md)
with [IndexedExchange](../../../../Reference/model/moe/kernels/exchange/gpu.md)
on GPU and [ContiguousExchange](../../../../Reference/model/moe/kernels/exchange/tpu.md)
on TPU.

## Read the mesh

The standard [GPT sharding rules](../../../../Reference/model/models/base.md)
use three mesh axes. For example, on eight devices you can put two
ranks on each axis.

| Mesh axis | What two ranks on this axis do |
|---|---|
| `DATA` | Process different examples with the same experts. |
| `EXPERT` | Start with different examples and own different halves of the expert list. |
| `SHARD` | Split the hidden features of each expert between two ranks. |

In this example the batch splits four ways across `DATA` and `EXPERT`.
With eight experts, each `EXPERT` rank owns four. A hidden layer of width
512 gives each `SHARD` rank 256 features. The total number of experts
doesn't change when you add a data replica.

Fully sharded data parallelism (FSDP) can also split stored parameters
across the data replicas between uses. Each projection still uses the
weights for its expert and its share of the features. See the
[expert guide](expert.md#give-an-expert-a-parameter) for the distinction
between creating a parameter per expert and choosing where to store it.

## Check what the compiler did

The [trainer](../trainer.md) applies FlexTape to the forward pass.
For a stand-alone layer, you can inspect the same rewrites with
[`trace`](../../../../Reference/model/flextape/engine.md).
Continue from the [layer example](layer.md#example).

```python
from theseus.model.flextape import trace


def run_layer(weights, embeddings, mask):
    """Return one vector per position, with zeros at padding positions."""
    return layer.apply(
        weights, embeddings, padding_mask=mask, deterministic=True
    )


with configuration(config):
    program, _ = trace(run_layer, variables, tokens, keep)
    print(program)
```

The tiny example lets you see the operations on one device.
To check actual communication, trace with the mesh, shapes, logical
axis rules and dtypes you plan to train with. Look for the following.

- **One ordering.** Both projections use the same counts and the same
  ordering of token choices. Building the permutation twice can leave
  two separate sorts in the graph.
- **Two projections.** The first matrix reads a token. The last produces
  a vector of the original width. The current fused kernels look for
  BF16 projections. Full FP32 or a single projection can leave ordinary
  JAX operations in the graph.
- **One exchange.** When both projections run on the owner, the
  [expert computation](expert.md) between them runs there too. The
  routine exchange carries vectors as wide as the input. Transfers the
  size of the hidden layer can mean the two projections ran separately.
  Counts, extra inputs and overflow rounds can add other transfers.

Keep the number of token slots per sender equal, padding included.
Divide the experts evenly among the owners and keep the tensor axis
separate from the axes that split examples. For a custom mesh, consult
the [Linen mapping rules](../../../../Reference/model/moe/ragged_vmap/linen.md).

A missed optimization can still produce the right answer. A dense
matrix multiply over every expert can make it much slower. Check the
compiled program before scaling up.

--8<-- "theseus/model/moe/README.md:numbers"
