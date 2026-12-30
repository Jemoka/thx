# `ragged_vmap`

The thing that you think you need and you do need to implement MoEs.

Write a function for **one token and its expert**. Suppose the first two
tokens go to expert 0 and the last goes to expert 1. The two experts share
a buffer of three rows, and each has its own weight matrix.

```python
import jax.numpy as jnp
from theseus.model.moe.ragged_vmap import Group, Split, ragged_vmap

sizes = jnp.array([2, 1])
x = jnp.array([[1.], [2.], [3.]])
weights = jnp.array([[[10.]], [[100.]]])

project = ragged_vmap(lambda x, w: x @ w, sizes, (Split(0), Group(0)))
project(x, weights)  # [[10.], [20.], [300.]]
```

`Split(0)` takes one row of `x`. `Group(0)` takes the matrix belonging to
that row's expert. Here the result is equivalent to this ordinary JAX code.

```python
first_expert = x[:2] @ weights[0]
second_expert = x[2:] @ weights[1]
jnp.concatenate([first_expert, second_expert])
```

**Pack the rows first.** The map only knows the counts. If the router
chose experts `[0, 1, 0]`, move the last token up next to the first one
before passing counts `[2, 1]`. Apply the same permutation to every
`Split` input. The [dropless MoE](../base.py) does this in `pack_and_sort`.

## a big'ol warning

Check what XLA actually compiles. It can turn a ragged dot into a dense
matrix multiplication.

<details>
<summary>Two examples from JAX 0.10.2 without the FlexTape kernels</summary>

These examples count arithmetic in the compiled forward projection.
The figures depend on the shapes, placement and compiler version.
They don't tell you the wall-clock speedup of a fused kernel.

### Standalone `ragged_vmap` · 64× the projection FLOPs

We compiled the projection above for 8 data-parallel GPUs with 8 experts, leaving placement to XLA. Each GPU starts with 512 rows and has all 8 weight matrices. Each row needs just one expert.

Here's what XLA gave **each GPU** on both H100 NVL and RTX PRO 6000 Blackwell (JAX 0.10.2, BF16).

```text
    [512, 256]   local rows
         |       all-gather rows from all 8 GPUs
         v
   [4096, 256]   every row
         |       zero out each expert's unassigned rows
         v
[4096, 8, 256]   rows x experts x features
         |       flatten the last two dimensions
         v
  [4096, 2048]   multiply by the stacked weights [2048, 512]
         |
         v
   [4096, 512]   every output row
         |       slice out this GPU's rows
         v
    [512, 512]   local output
```

That's 8x as many rows per GPU. The multiply is also 8x wider, since it still multiplies all those zeros. That's **64x the forward matmul FLOPs** for this projection. So if you are going to use this double check what XLA lowers your map into!!

### Theseus `MoE` · 8× the projection FLOPs on GPU

`MoE` keeps each device's rows local in this data-parallel setup.
We compiled with 8 devices, 8 experts and 2 experts per token.
Each device starts with 2048 tokens, so it has 4096 assignments.

On L40, H100 NVL and RTX PRO 6000 Blackwell, XLA compiled the first
projection into one dense multiply (JAX 0.10.2, BF16).

```text
   [4096, 1024]   local assignments
         |        zero out each expert's unassigned rows
         v
[4096, 8, 1024]   assignments x experts x features
         |        flatten the last two dimensions
         v
   [4096, 8192]   multiply by the stacked weights [8192, 4096]
         |
         v
   [4096, 4096]   local output
```

The all-gather is gone. The multiply is still 8× wider than applying
only the assigned expert to each row.

On **TPU v6e**, XLA used a ragged-dot kernel for both projections.
It passed the expert counts to the kernel and skipped the dense expansion.

</details>

## What does the function see?

Both markers remove the axis they select. A shared input keeps all its axes.
Use one marker per array. A marker on a dictionary or tuple applies to
every array inside it.

| Input | Marker | Function sees |
| --- | --- | --- |
| `[tokens, width]` | `Split(0)` | One token, `[width]` |
| `[sequences, length, width]` | `Split(0)` | One sequence, `[length, width]` |
| `[experts, width, hidden]` | `Group(0)` | One matrix, `[width, hidden]` |
| `[width, experts]` | `Group(-1)` | One bias vector, `[width]` |
| `[width, hidden]` | `None` | The same matrix for everyone, `[width, hidden]` |

Given one embedding, `x.mean(axis=0)` averages its features. Given one sequence,
it averages along that sequence. Neither call can see the other rows
assigned to the same expert. Route whole sequences if attention inside
each sequence is part of your expert.

An array captured from the surrounding Python function is shared. If a
bias table has one entry per expert, pass it as a `Group` argument. JAX
can't infer which dimension indexes experts from its shape or sharding.

### Can I return both token and expert results?

Yes. Suppose you want to log the magnitude of every expert's bias,
including experts that got no tokens.

```python
def expert(token, bias):
    return token + bias, jnp.abs(bias)


run = ragged_vmap(
    expert,
    group_sizes=jnp.array([2, 0, 1]),
    in_axes=(Split(0), Group(0)),
    out_axes=(Split(0), Group(0)),
)

tokens = jnp.array([1., 2., 3., 0.])
biases = jnp.array([10., -20., 30.])
outputs, magnitudes = run(tokens, biases)
# outputs      [11., 12., 33., 0.]
# magnitudes   [10., 20., 30.]
```

Expert 1 has a bias and no tokens. The third token therefore uses
expert 2's bias. Only three rows are assigned, so the map returns zero
in the fourth row, even if the expert would add a bias to a zero input.

Choose a marker for each result in a tuple, dictionary or other JAX pytree.
The map tracks which inputs each operation used.

| Result depends on | `out_axes=None` | `out_axes=Group(0)` | `out_axes=Split(0)` |
| --- | --- | --- | --- |
| Shared values only | Once | Repeat per expert | Repeat per token |
| An expert's data, without reading tokens | Error | Once per expert | Look up each token's expert |
| A token or its position | Error | Error | Once per token |

Requesting a `Group` result never sums tokens. Even `token * 0 + bias`
still reads a token. A `Split` result needs at least one `Split` input
to determine the buffer length.

### Where am I in the group?

Name the mapped axis with `axis_name="tokens"`. You choose the name so
`axis_index("tokens")` from this package can refer to that map. It counts
positions from zero within each group. With counts `[2, 0, 1]`, the three
positions are `[0, 1, 0]`.
For the expert IDs `[0, 0, 2]`, pass `jnp.arange(3)` as a `Group(0)` input.

### What if each example has different counts?

Each leading dimension of `group_sizes` indexes independent examples.
For counts shaped `[batch, experts]`, the map takes the batch off first.
Then `Split(0)` selects a token from `[batch, tokens, width]`.
Every example uses the same `Group(0)` weights `[experts, width, hidden]`.
Both mapped outputs keep the batch dimension, so a `Group(0)` result has
shape `[batch, experts, ...]`. A shared result is returned once.

### Does padding contribute to gradients?

Suppose one real token and one padding row use the same scale.

```python
import jax

run = ragged_vmap(
    lambda token, scale: jnp.sqrt(token * scale),
    group_sizes=jnp.array([1]),
    in_axes=(Split(0), None),
)

tokens = jnp.array([4., 0.])
run(tokens, 1.)  # [2., 0.]

gradient = jax.grad(lambda scale: run(tokens, scale).sum())
gradient(1.)  # 1.
```

The real token contributes 1 to the scale gradient. The padding row
would differentiate `sqrt(0)`. Multiplying that infinite derivative by
zero gives `NaN`. The map discards the padding contribution **before**
adding the rows together. An empty expert contributes nothing to a loss
on token outputs. A loss on a `Group` output still sees every expert.

Real tokens and requested `Group` or shared results have ordinary JAX
derivatives. For example, `jnp.where(x > 0, jnp.sqrt(x), 0.)` can still
give a `NaN` gradient at zero. Put a safe input inside the square root
for the inactive branch.

## What does the caller need to check?

Supply at least one group, integer counts, one entry per group in each
`Group` input and the same buffer length in all `Split` inputs. The map
checks these requirements. All the counts can be zero.

**Invalid counts and inconsistent packing are undefined behavior.**
For each example, counts must be nonnegative, their sum must fit the
buffer, and the consecutive groups in every packed input must match the
counts. Leave unused rows at the end. The map checks for negative counts
and an oversized sum when the counts are concrete and locally readable.
For counts traced under `jit` or split across hosts, invalid values can
silently select the wrong expert.
The map never receives the original IDs to check your ordering. A smaller
sum always means padding.

When different hosts own different counts, pass the counts as an
argument to the compiled function and build the map inside it. JAX
cannot capture an array split across hosts as a constant in a closure.

**Nonfinite projection weights.** If you pass `NaN` or infinity in an
expert's weight matrix, the results for other experts are also undefined.
A dense ragged dot can multiply those weights by zero on rows assigned
elsewhere, even when that expert has no tokens.

**Dropping an output does not create padding.** Suppose a buffer holds
two real rows and a third row full of `NaN` values. With counts `[1, 1]`,
the third row is padding. With counts `[1, 2]`, expert 1 processes it.
Even if a later scatter drops that answer, its weight gradient can still
contain `NaN` because the projection multiplies the input by zero.
Gradients for counted rows with nonfinite inputs are undefined.

Write a pure JAX function with fixed output shapes. Custom operations
need batching rules and, for training, valid derivatives. Effects such
as `jax.debug.print` raise.
Use `jax.lax.scan` for a fixed number of steps if you need reverse-mode
gradients. A data-dependent `jax.lax.while_loop` has no reverse-mode rule.

Batching must give the same result as calling the function separately
on each row. Use JAX's default Threefry generator for independent draws.
The `rbg` and `unsafe_rbg` generators use only the first key in a batch.
Their results can change when rows move between devices, so independent
draws with these generators are unsupported.

### Can I map over another batch?

Yes. For a batch of losses with shared expert weights, apply `jax.vmap`
to the loss or to `jax.value_and_grad(loss)` and then wrap the result
in `jax.jit`. This lets the mapper see which inputs vary by example.

The order matters for a grouped projection. If you first compile the
projection or put it behind `jax.checkpoint`, JAX can record a ragged
dot before it sees the outer batch. JAX 0.10.2 can batch that dot only
when the rows, weights and counts all carry the new axis at position
zero. Sharing the counts or weights at that point can raise
`NotImplementedError`. Mapping a saved pullback or asking for an entire
Jacobian with `jax.jacrev` can reach the same limitation. An ordinary
gradient of a scalar loss uses one pullback.

## What if my experts are Linen modules?

Give the map a module class and tell it which variable collections belong
to each expert. Here the first two tokens share a kernel and bias, and
the third uses the other expert's parameters.

```python
import jax
import jax.numpy as jnp
from flax import linen as nn
from theseus.model.moe.ragged_vmap import Group, linen

Experts = linen.ragged_vmap(
    nn.Dense,
    variable_axes={"params": Group(0)},
    split_rngs={"params": True},
)
experts = Experts(features=8)
tokens = jnp.ones((3, 4))
counts = jnp.array([2, 1])
variables = experts.init(jax.random.key(0), tokens, group_sizes=counts)
answers = experts.apply(variables, tokens, group_sizes=counts)
# variables["params"]["kernel"].shape == (2, 4, 8)
# answers.shape == (3, 8)
```

- `in_axes` selects which positional inputs reach each call. Keywords
  such as `deterministic` are shared. The map consumes `group_sizes` itself.
- `variable_axes` determines what each expert can see. Use `Group` for
  separate parameters or `None` for shared parameters. Mutable collections
  obey the same rule. A grouped counter incremented by one advances once
  per group, even an empty one. It can't collect a token-dependent update.
- `split_rngs` determines which groups get independent keys. For dropout,
  set `"dropout": True` and pass `rngs={"dropout": key}` to `apply`.
  The map uses the example and position within the group for each draw.
  Setting `"dropout": False` shares masks at matching positions across
  experts in the same example. Relying on Linen's fallback to a parameter
  key can reuse masks across rows. Changing which tokens make up an
  example changes the keys and positions, and therefore the masks.
- `shard_groups_by` and `shard_batch_by` name logical axes for placement.
  The number of experts must divide evenly across the chosen devices.
  The map constrains the first batch dimension when it divides evenly.
  If both dimensions of one array ask for the same mesh axis, the expert
  dimension gets it.

### Where does the bias live?

Suppose 128 experts are split evenly across eight devices. Each device
needs the biases of its 16 experts. `Group(0)` tells the map which row
of the bias table each expert reads. `shard_groups_by` tells it where to
do that work.

The caller also chooses how to store parameters and gradients between
steps. If it requests a full bias table on each device, XLA gathers
the 16 local gradient rows into a table of 128 rows on every device.
To keep those rows local, shard the first axis of the bias and its
gradient across the expert devices. Linen's `metadata_params` adds an
axis name to variables that already carry partitioning metadata.
An ordinary bias initializer returns a plain array with no axis names.

## What happens when you compile it?

JAX traces one token and its group parameters. The interpreter keeps
parameters grouped until an operation needs an individual token.
`x @ w` with a `Split` token and a `Group` matrix becomes a ragged dot.
For ordinary arithmetic like `x + bias`, the interpreter looks up one
bias per token. This lookup can be expensive for large parameters.

### Fusing the two projections independently

If a token picks two experts, it has two assignments. Suppose A picks
experts 2 and 0, then B picks 0 and 3. A stable sort of the four expert IDs
`[2, 0, 0, 3]` gives the permutation `[1, 2, 0, 3]`. Dividing those
positions by two and rounding down gives `[0, 1, 0, 1]`, so the input
rows to read are A, B, A, B.

```python
import jax


def expert(x, up, down):
    h = jax.nn.gelu(x @ up)
    return h @ down


def project_choices(x, up, down, counts, order, choices_per_token):
    run = ragged_vmap(expert, counts, (Split(0), Group(0), Group(0)))
    token_ids = order // choices_per_token
    y = run(x[token_ids], up, down)
    return jnp.zeros_like(y).at[order].set(y, unique_indices=True)
```

The [FlexTape](../../flextape/README.md) input rule can read the requested
tokens directly in the first projection. The output rule can write the
last projection directly into the original assignment order. A token can
be read twice, but each assignment needs its own destination. Passing
duplicates with `unique_indices=True` is undefined behavior. The caller
can now weight each answer and sum the two choices per token.

Each rule can match on its own. Both use BF16 matrices and int32 indices
and counts. A kernel processes a small rectangle of a matrix called a
tile. The standalone example above has too few rows for a tile, so JAX
runs the original computation. In a batched `MoE`, a sender can contribute
any number of rows. The compiler pads the local projection to a full
tile and leaves the counts alone. A partial feature tile is filled with
zeros on the device doing the multiplication. The extra columns never
travel between devices.

Suppose an expert normalizes its input before the first dot and adds
the input back after the second. Neither dot touches a permutation.
When every data replica has all the experts, the grouped dot rule can
still project each replica's own rows. The replicas share the weights
and can have different counts. This rule needs whole row tiles. For
example, 64 tokens with two choices fill a 128-row tile even when a
padding mask leaves some rows unused.

The optimized kernels support reverse-mode differentiation.
Use `THESEUS_PURE_JAX=1` to check the
reference computation. For forward-mode differentiation, leave the
projection out of the rewrite with [`hole`](../../flextape/hole.py).

### Sharing an exchange

With expert parallelism, one device starts with the token and another
may hold its expert's parameters. If both projections use the same
counts and permutation, [`LocalExperts`](../../flextape/flextapes/local_experts.py)
can send the token over, run both projections there and return the answer.
The hidden activations stay with the expert. If the rules fire separately,
those activations can make an extra round trip.

The map records the calculation for one token before looking up group
parameters. The device running the expert repeats that calculation with
its own counts and weights. It can use a captured shared scale, read a
second `Split` input such as a packed residual, or leave a `Group` result
such as a bias statistic available to the caller. Extra packed inputs
or outputs can require extra transfers.

An activation can supply its own derivative. For example, `jax.nn.relu`
specifies what happens at zero. The owner runs the activation and its
derivative together, including when it recomputes a checkpointed result.

Linen tells the shared exchange which mesh axes own the groups and
which split the senders. The names you pass to `shard_groups_by` and
`shard_batch_by` can differ from the model's defaults. For example,
you might use `"groups"` for the owners and `"examples"` for all the
senders. Each owner must be part of the sender mesh. The order of
those axes matters. Changing it between the router and the map can
make XLA redistribute the batch.

A plain `ragged_vmap` has no placement arguments. It uses the model's
`"n_expert"` and `"batch"` rules for a shared exchange. The two
independent projections also use those defaults. If the shapes or
placements do not match a rewrite, JAX can choose a more expensive
plan, including gathering weights.

### Why did my expert miss the shared exchange?

Start with the graph for one sender. Check these points in order.

1. **Routing.** The sender uses one stable `argsort` of its flattened
   integer expert IDs. The gather and weighted scatter use the same
   permutation, and the two projections use the counts from the same
   map. The permutation and counts must be int32. Recomputing an
   equivalent permutation can leave two separate sorts in the graph.
2. **Projections.** Look for two distinct grouped matrix multiplies
   with BF16 rows and weights. The first reads the input width and the
   last produces the output width. A transposed weight or two contracted
   feature axes can still form one matrix. For example, a weight with
   shape `[width, heads, channels]` projects to `heads * channels` values.
   The expert gets `[heads, channels]` back before its next operation.
   A single projection, FP32 math throughout, or a dot with its own
   batch of matrices can leave one or both boundaries unfused.
3. **Placement.** Every sender must have the same number of token
   slots, including padding. Divide experts evenly across the owners.
   Keep the tensor axes for `n_embd_ff` separate from the sender axes.
   For each matrix, at least one feature dimension must divide evenly
   across those tensor ranks. An additional active mesh axis outside
   these two sets also prevents this rewrite.

There is no list of allowed activation functions. The owner runs the
token program, including its biases, gates and residuals. A separate
consumer of an intermediate can still require work on the sender.
When checking a compiled training step, inspect the shapes of the
transfers. A transfer as wide as the hidden layer can be evidence of
two independent exchanges. Count the loop body separately from the
first pass. Its transfers run only when another round is needed.

### What travels between devices?

Suppose a token picks experts 0 and 3 on one device and expert 5 on
another. The devices exchange counts and offsets first. These tell the
sender where to put each row. The hidden activations stay with the experts.

- **GPU.** Send two copies, one to each device. The first device gets two
  entries in a small table. Each says which token to read and how to weight
  the answer. That device adds its two answers before sending one row back.
  The sender adds that row to the answer from the second device.
- **TPU.** Send three copies, one per choice. The first device receives
  one row for expert 0 and one for expert 3. The second receives one for
  expert 5. Each expert can read its rows in order without a local sort.
  Each reply replaces its input in the sender's buffer. The sender applies
  the three weights and sums the answers.

An owner reserves space for one sender's worth of choices plus some
room for uneven traffic. A GPU takes as many complete senders as fit.
A TPU fills a consecutive range of expert rows, which can end partway
through a sender's choices. The next round picks up where it left off.
This bounds the space for hidden activations even when every token picks
the same expert. The counts, offsets and weights still depend on the
number of experts and devices.

The backward pass keeps the first round's projections and recomputes
any overflow. It sends gradients back to the original tokens and routing
scores. An expert that receives no assignments contributes zero to a
loss on token outputs.

Recomputation visits one expert at a time. Suppose each sender has
2,048 tokens and each token picks eight experts. One round has room
for a little over 16,384 choices. Even if a device owns just one expert,
it recomputes about 2,048 rows at a time. A busy expert takes several
passes through its rows. Those passes reuse the tokens on the device.

For the usual pair of projections, one round sends embeddings out and
answers back. Backpropagation sends two more sets of rows. Each extra
round also repeats its dispatch to recover the inputs for the gradient.
The devices exchange small tables of counts and offsets separately.
Large GPU messages can be split into slices so that several copy programs
work on the same message in parallel.

On GPU, each owner adds its weighted answers in FP32 and sends one
BF16 row per token. The sender adds the replies in FP32.
The transfer still rounds each owner's sum. For example, an owner that
adds 256 and 1 sends 256 in BF16. If a second owner sends −256, the
result is zero even though adding all three numbers in FP32 gives one.

On TPU, the sender rounds each weighted answer to the activation dtype
and sums the choices in FP32. The backward pass accumulates a busy
expert's weight gradients across consecutive slices in FP32. Partial
gradients from different senders or rounds can still round separately.
Expect small differences when the grouping or summation order changes.

For tensor parallelism, the input projection splits the features it
produces. The output projection takes the same split on its input. A
device can therefore keep its share of the hidden layer even when the
hidden layer is narrower than the token embedding. A partial feature
tile may need local padding.
