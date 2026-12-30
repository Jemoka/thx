# FlexTape

![Flex Tape](https://i.kym-cdn.com/photos/images/original/001/630/235/7b2.gif)

> That's alotta peephole optimizations!

Don't like the compiler? Fuck the compiler! You do it then. Oh? You are too lazy to do it? Fine! I'll try my best to find it and do it for you!

## Key Insight
`slap`

### Key Insight (Phil Swift's Version)
`slap` [a patch onto ordinary jax and we will use the visitor pattern to rewrite any model code that we see]

Apply `slap` before gradients, JIT or other transformations.
For example, use `jax.jit(jax.grad(slap(loss)))`.

> That's alotta damage!

## Comment Section

> Jack, but this is such a bad abstraction. Silent speedups transparent to the user that require
> random things to match? What if [grumble grumble grumble grumble]

Yk that the XLA complier does this too right? Like it has rules that it uses to speed things up
and not always. If you don't like it you should observe that **all FlexTapes, applied or not, should
never be WRONG**. And so then if a profiler want to care they can do some compiler-driven development.

And if we write the matchers correctly and as we get better ones, we can spend that time speeding
up people's random experiments for free with increasing bags of tricks. How nice of us.

## Warning
**FlexTape compares only the forward computation by default.**
Two functions can return identical values and define different gradients.
JAX differentiates the replacement, including any custom derivative on
`run`. Override `FlexTape.equivalent` if your rule needs stricter checks.

Use `hole(f(x))` to prevent every rule from rewriting `f(x)`.
Gradients still pass through `hole`.

## Examples

### Make a FlexTape

```python
import jax
import jax.numpy as jnp

from theseus.model.flextape import FlexTape
from theseus.registry import flextape


@flextape("squared_relu")
class SquaredReLU(FlexTape):
    NICE = 0  # Higher values run later.

    @staticmethod
    def match(x: jax.Array) -> jax.Array:
        return jnp.square(jax.nn.relu(x))

    @staticmethod
    def run(x: jax.Array) -> jax.Array:
        positive = jax.nn.relu(x)
        return positive * positive
```

The [built-in rule](flextapes/squared_relu.py) uses a custom VJP to reuse the ReLU output during backpropagation.

### Write a matcher

Sometimes rule authors wants to ship matchers with their rules because
they actually read the big fat warning above and don't like it. Fine.

Override `equivalent` to decide which operations your rule can replace.
FlexTape calls it once for each pair of operations it compares.
`pattern` comes from `match`. `candidate` comes from your model.

For example, skip any expression that defines a custom derivative.
Call `super().equivalent` to keep the usual checks for everything else.

```python
from jax.extend import core


class StrictSquaredReLU(SquaredReLU):
    @classmethod
    def equivalent(cls, pattern, candidate):
        if candidate.primitive in (
            core.primitives.custom_jvp_call_p,
            core.primitives.custom_vjp_call_p,
        ):
            return False
        return super().equivalent(pattern, candidate)
```

Try it with `@slap(tapes=[StrictSquaredReLU])`. JAX gives `jax.nn.relu`
a custom derivative, so this rule leaves the entire squared ReLU alone.

### Reuse a checked index

In `match_inputs`, yield `index.aval` to accept any array with that shape
and dtype. Yield `index` to require the exact variable you inspected.

For example, suppose a token picked two experts. The router sorts all
choices by expert. Positions 4 and 5 both belong to token 2, so dividing
either position by 2 gives the same token index. A projection that writes
directly to token 2 could overwrite one answer.

[RestoredMatmul](flextapes/project_combine.py) checks that the positions
come from a permutation and binds the original sort result. It writes to
positions 4 and 5 separately, then weights and adds the two answers.
Another index array with the same shape could contain repeats.

[PermutedMatmul](flextapes/permute_project.py) can fuse the input gather
independently. When both projections belong to the same ragged map,
[LocalExperts](flextapes/local_experts.py) tries to run them on the owner
with one dispatch and one return. Both independent rules remain available
when the shared exchange cannot match.

### Replay a token with its own parameters

Suppose expert A receives two tokens and expert B receives one. The sender
looks up the biases in the order `[a, a, b]`. The device running B sees
its token at row zero. Reusing row zero of that expanded table would give
it A's bias.

An unrestricted slot can capture the expanded table. It expects the same
row order on replay. The ragged map also records the function for one
token, before that lookup. Replaying it with B's weights and counts makes
the lookup produce `[b]`. Per-sender dropout keys follow the sender that
supplied the token.

### Capture a function

Use `slot[0](x)` in `match` when you want to reuse a calculation from
the model. For example, suppose you want to process scores in chunks.
The model might apply `tanh` to each score or leave it unchanged.

```python
from theseus.model.flextape import FlexTape, slot, slots


class ScoreSum(FlexTape):
    @staticmethod
    def match(x, w):
        return slot[0](x @ w.T).sum()

    @staticmethod
    def run(x, w):
        return slots[0](x @ w.T).sum()
```

Number slots from 0 without gaps. Use a number twice to require
the same operations and constants in both places. Read `slots` inside
`run`. Each replacement has its own captures.

### Try optimisations not on by default

The `SquaredReLU` rule didn't actually provide that much gains, so we
didn't enable it by default. But you can! By following the below:

```python
import jax
import jax.numpy as jnp

from theseus.model.flextape import hole, slap, trace
from theseus.model.flextape.flextapes import SquaredReLU


def loss(x):
    return jnp.square(jax.nn.relu(x)).sum()


x = jnp.array([-2.0, 0.0, 3.0])
gradient = jax.jit(jax.grad(slap(loss, tapes=[SquaredReLU])))
print(gradient(x))  # [0. 0. 6.]
```

### `slap` semantics for what is enabled

theseus applies the registered rules in training and evaluation.
Pass extra rules in `tapes`. Set `default=False` to skip the registry.
Both `slap` and `trace` accept these options.

```python
defaults = slap(loss)
with_relu = slap(loss, tapes=[SquaredReLU])
only_relu = slap(loss, default=False, tapes=[SquaredReLU])
original = slap(loss, default=False)
```

### See what changed

JAX calls its list of operations a Jaxpr. Use `trace` to inspect the
rewritten Jaxpr without running a training step. The second result tells
JAX how to put the outputs back into their original structure.

```python
program, _ = trace(loss, x, tapes=[SquaredReLU])
print(program)


def protected_loss(x):
    return hole(jnp.square(jax.nn.relu(x))).sum()


program, _ = trace(protected_loss, x, tapes=[SquaredReLU])
print(program)  # The square is still there.
```

## FlexTapes

By default, `@slap` tries the registered rules plus any rules in `tapes`.
An empty list keeps the defaults. Each class runs at most once per trace.

To try just two rules, turn off the defaults.

```python
import jax
import jax.numpy as jnp

from theseus.model.flextape import slap
from theseus.model.flextape.flextapes import ReplayGELU, SharedCenter

@slap(default=False, tapes=[ReplayGELU, SharedCenter])
def normalize_and_activate(x):
    centered = x - x.mean(axis=-1, keepdims=True)
    normalized = centered / jnp.sqrt(x.var(axis=-1, keepdims=True) + 1e-5)
    return jax.nn.gelu(normalized)
```

Rules that define a custom backward pass with `jax.custom_vjp` support
`jax.grad`. For a direct `jax.jvp`, protect the expression with `hole`
or use `default=False` and list only rules that support forward-mode differentiation.

### Available FlexTapes

To import an optional FlexTape, find it under `theseus.model.flextape.flextapes`.
For example, import `SeparateSwap` from `theseus.model.flextape.flextapes.rope`.

A few rules operates on the same expression. FlexTape tries lower `NICE` values first
in those cases and if the AST still mateches a different rule we will keep mapping.

**Generally there's no good reason why a particular rule is in the library**. But ones that are enabled
by default do not hurt any of the target platforms (B200/300, H100/200, Ada6000, or RTX B6000) and helps
at least one.

These can and will be very agent generated, I may even have a CI update them daily :)

**Table of Contents**:

- [Enabled by default](#enabled-by-default)
- [Token and position embeddings](#token-and-position-embeddings)
- [LayerNorm](#layernorm)
- [RMS normalization and residual connections](#rms-normalization-and-residual-connections)
- [Activation functions and gated layers](#activation-functions-and-gated-layers)
- [Projections and shared weights](#projections-and-shared-weights)
- [Rotary positions and attention heads](#rotary-positions-and-attention-heads)
- [Dropout and ranking](#dropout-and-ranking)
- [Expert routing and projection](#expert-routing-and-projection)
- [Packing and combining expert outputs](#packing-and-combining-expert-outputs)
- [Vocabulary projection and chunking](#vocabulary-projection-and-chunking)
- [Cross-entropy and softcapping](#cross-entropy-and-softcapping)
- [Masked tokens and diffusion](#masked-tokens-and-diffusion)
- [Selected tokens and final layers](#selected-tokens-and-final-layers)
- [Policy losses and token probabilities](#policy-losses-and-token-probabilities)
- [Generation](#generation)
- [Recurrent state updates](#recurrent-state-updates)
- [Linear systems](#linear-systems)
- [Image and stochastic depth](#image-and-stochastic-depth)


### Enabled by default

| FlexTape | What it does | On by default? |
| --- | --- | --- |
| [ChunkedUnembed](flextapes/unembed.py#L17-L18) | Computes vocabulary scores and cross-entropy in chunks to save memory. | Yes |
| [GatherExpertGradients](flextapes/routemoe_combine.py#L20-L21) | Reads a fixed slot's gradient from the token that filled it. | Yes |
| [GroupedMatmul](flextapes/ragged_dot.py#L20-L21) | Multiplies consecutive groups of BF16 rows by their own matrices on GPU and TPU. | Yes |
| [LocalExperts](flextapes/local_experts.py) | Runs both indexed projections and the mapped token function on the expert owner with one dispatch and return. | Yes |
| [MaskedGather](flextapes/fusion_gather.py#L16-L17) | Sends the gradient to the selected class by comparing class indices. | Yes |
| [PermutedMatmul](flextapes/permute_project.py) | Reads the selected token rows during a grouped projection. | Yes |
| [RestoredMatmul](flextapes/project_combine.py) | Writes a grouped projection directly to unique destination rows. | Yes |
| [ProjectionSlices](flextapes/qwen_projection.py#L15-L16) | Joins gradients from three adjacent slices of a projection. | Yes |
| [ReplayGELU](flextapes/gelu.py#L10-L11) | Saves only the input to `jax.nn.gelu(x)` and recomputes intermediate values during backpropagation. | Yes |
| [ReplaySwiGLU](flextapes/gated_swiglu.py#L18-L19) | Recomputes the sigmoid and its derivative from the gate input. | Yes |
| [SharedCenter](flextapes/layernorm_shared.py#L108-L109) | Saves centered features once and doubles them during LayerNorm backpropagation. | Yes |
| [SplitProjection](flextapes/generation.py#L20-L21) | Computes the last prompt position separately so XLA can discard unused scores. | Yes |
| [Unroll](flextapes/qwen_scan.py#L118-L119) | Runs several consecutive updates of the gated delta state in each loop iteration. | Yes |
| [UnrolledReadout](flextapes/qwen_scan.py#L195-L196) | Computes independent outputs together after the state updates. | Yes |
| [UnrolledReadoutBackward](flextapes/qwen_adjoint.py#L202-L203) | Batches matrix products that do not depend on the next state gradient. | Yes |

### Token and position embeddings

| FlexTape | What it does | On by default? |
| --- | --- | --- |
| [AdaptiveEmbedding](flextapes/embedding_hot.py#L141-L142) | Only split out the final row when it occurs at least 32 times. | No |
| [AnchorEmbedding](flextapes/embedding_hot.py#L299-L300) | Reduce repeats of the first token in each sequence together. | No |
| [CollapseEmbedding](flextapes/embedding_hot.py#L207-L208) | Replace the first mask update with the sum of all mask updates. | No |
| [FrequentEmbedding](flextapes/embedding_hot.py#L114-L115) | Use a histogram to identify the most frequent token in this batch. | No |
| [GroupFourEmbedding](flextapes/embedding.py#L175-L176) | Sort the tokens and combine each group of four equal row numbers. | No |
| [LeaderEmbedding](flextapes/embedding_sorted.py#L152-L153) | Initialize each token from its first sorted occurrence. | No |
| [LearnedPositions](flextapes/embedding_positions.py#L14-L15) | Broadcast consecutive position vectors when every sequence is full. | No |
| [MatrixPositions](flextapes/embedding_positions.py#L216-L217) | Use position membership matrices on both passes. | No |
| [MergedEmbedding](flextapes/embedding_sorted.py#L251-L252) | Combine homogeneous windows of four in one scatter operation. | No |
| [OrderedEmbedding](flextapes/embedding_sorted.py#L45-L46) | Read rows in sorted order, then restore the original token order. | No |
| [PackedEmbedding](flextapes/embedding_sorted.py#L74-L75) | Pack each token ID and position into one integer for sorting. | No |
| [PadEmbedding](flextapes/embedding_hot.py#L66-L67) | Sum gradients for row zero separately when zero is the padding ID. | No |
| [PaddedPositions](flextapes/embedding_positions.py#L137-L138) | Multiply a token membership matrix by the incoming gradients. | No |
| [PlannedEmbedding](flextapes/embedding_sorted.py#L11-L12) | Save sorted IDs and their original positions during the forward pass. | No |
| [PopularEmbedding](flextapes/embedding_hot.py#L340-L341) | Use a matrix product for up to 32 frequent vocabulary rows. | No |
| [PopularGroupEmbedding](flextapes/embedding_hot.py#L381-L382) | Group the remaining tokens after summing the most frequent rows. | No |
| [PositionZero](flextapes/embedding_positions.py#L103-L104) | Sum the contributions to position zero outside the regular scatter. | No |
| [ReservedEmbedding](flextapes/embedding_hot.py#L13-L14) | Sum the last row separately when many tokens share a mask ID. | No |
| [ReservedGroupEmbedding](flextapes/embedding_hot.py#L271-L272) | Sum the mask row separately and group other tokens four at a time. | No |
| [ReservedLeaderEmbedding](flextapes/embedding_sorted.py#L313-L314) | Sum the mask row separately and seed each remaining sorted run. | No |
| [ReservedMatmulEmbedding](flextapes/embedding_sorted.py#L338-L339) | Sum the mask row separately and multiply eight-token membership matrices. | No |
| [ReservedMergedEmbedding](flextapes/embedding_sorted.py#L363-L364) | Sum the mask row separately and scatter the remaining windows once. | No |
| [ReservedScanEmbedding](flextapes/embedding_sorted.py#L289-L290) | Sum the mask row separately and scan the remaining sorted rows. | No |
| [ReservedSeedEmbedding](flextapes/embedding_hot.py#L243-L244) | Sum the mask row separately and seed all other rows before addition. | No |
| [ScanEmbedding](flextapes/embedding_sorted.py#L109-L110) | Sum each run of equal IDs with a parallel prefix scan. | No |
| [SeedEmbedding](flextapes/embedding.py#L132-L133) | Write the first contribution directly, then add the remaining ones. | No |
| [SeedGroupedEmbedding](flextapes/embedding.py#L259-L260) | Seed each destination once, then group the remaining contributions. | No |
| [SequenceEmbedding](flextapes/embedding.py#L228-L229) | Sort within each sequence before grouping its repeated tokens. | No |
| [SequencePositions](flextapes/embedding_positions.py#L250-L251) | Give each sequence a separate buffer before summing across the batch. | No |
| [ShiftedPositions](flextapes/embedding_positions.py#L284-L285) | Align left-padded sequences by their first token before adding gradients. | No |
| [ShortEmbedding](flextapes/embedding_hot.py#L176-L177) | Scatter into a shorter table and append the sum for the final row. | No |
| [WideEmbedding](flextapes/embedding.py#L13-L14) | Add gradients in at least float32 before casting back to the table dtype. | No |
| [WindowEmbedding](flextapes/embedding_sorted.py#L182-L183) | Sum equal tokens in windows of eight sorted rows. | No |
| [WindowMatmulEmbedding](flextapes/embedding_sorted.py#L229-L230) | Use a batched matrix product to sum each eight-token window. | No |

### LayerNorm

| FlexTape | What it does | On by default? |
| --- | --- | --- |
| [CenterLayerNorm](flextapes/layernorm.py#L13-L14) | Use one subtraction for both the numerator and the variance. | No |
| [DeferredSquare](flextapes/layernorm_replay.py#L64-L65) | Delay forming the derivative of the square inside the variance. | No |
| [InverseLayerNorm](flextapes/layernorm.py#L49-L50) | Replace division by a square root with multiplication. | No |
| [PackParallelNorm](flextapes/layernorm_parallel.py#L119-L120) | Apply both sets of learned parameters with one broadcast. | No |
| [ProjectNormalized](flextapes/layernorm_projection.py#L302-L303) | Use normalized float32 features to differentiate the projection. | No |
| [ProjectSavedCast](flextapes/layernorm_projection.py#L207-L208) | Recover a projection's left operand from rounded features. | No |
| [ProjectSavedStatistics](flextapes/layernorm_projection.py#L255-L256) | Recover normalized rows from two saved scalars per row. | No |
| [RecenteredLayerNorm](flextapes/layernorm_replay.py#L135-L136) | Reconstruct the centered features from the input during backward. | No |
| [ReplayLayerNorm](flextapes/layernorm_replay.py#L12-L13) | Keep only the input and repeat LayerNorm during backward. | No |
| [ReplayProjection](flextapes/layernorm_projection.py#L159-L160) | Recompute all of LayerNorm for the matrix gradient. | No |
| [RowDotLayerNorm](flextapes/layernorm.py#L121-L122) | Express the sum of squared deviations as a dot product. | No |
| [SaveCast](flextapes/layernorm_affine.py#L182-L183) | Save the rounded normalized values for the scale gradient. | No |
| [SaveCenter](flextapes/layernorm_affine.py#L113-L114) | Recover the normalized values when computing the scale gradient. | No |
| [ShareParallelNorm](flextapes/layernorm_parallel.py#L76-L77) | Normalize one input for two independently learned branches. | No |
| [SharedInverseLayerNorm](flextapes/layernorm.py#L84-L85) | Compute the centered values once and reuse them to calculate variance. | No |
| [WideParallelNorm](flextapes/layernorm_parallel.py#L168-L169) | Add the incoming branch gradients in float32. | No |

### RMS normalization and residual connections

| FlexTape | What it does | On by default? |
| --- | --- | --- |
| [DotSquareRMS](flextapes/normres_rms.py#L160-L161) | Find the root mean square using a dot product. | No |
| [DotWeightRMS](flextapes/normres_rms.py#L230-L231) | Compute each learned weight gradient as a dot product across rows. | No |
| [LearnedRMS](flextapes/normres_rms.py#L24-L25) | Reconstruct learned RMS normalization from one saved scalar per row. | No |
| [PairedBlend](flextapes/normres_blend.py#L22-L23) | Combine the two scalar gradients of a weighted sum. | No |
| [PairedBlendRMS](flextapes/normres_blend.py#L135-L136) | Rebuild a normalized weighted sum while computing both scalar gradients. | No |
| [RawRowRMS](flextapes/normres_rms.py#L268-L269) | Use the original row for the gradient projection, then restore its scale. | No |
| [ScaleAfterProjections](flextapes/normres_projection.py#L17-L18) | Apply the inverse RMS after two projections of the same normalized rows. | No |
| [ScaleLastRMS](flextapes/normres_rms.py#L335-L336) | Apply each row's inverse RMS once at the end of the input gradient. | No |
| [SharedProductRMS](flextapes/normres_rms.py#L301-L302) | Reuse one product in both normalization gradients. | No |
| [TiledSquareRMS](flextapes/normres_rms.py#L196-L197) | Split the sum of squares into independent groups of features. | No |

### Activation functions and gated layers

| FlexTape | What it does | On by default? |
| --- | --- | --- |
| [ExplicitGELUCubic](flextapes/gelu_rewrites.py#L12-L13) | Write the cube in approximate GELU as two multiplications. | No |
| [PowerDown](flextapes/gated_power.py#L12-L13) | Keep the input of squared ReLU and the projection matrix. | No |
| [ReplayGELUMLP](flextapes/gelu_mlp.py#L130-L131) | Recompute the first dense layer when differentiating a two-layer MLP. | No |
| [ReplayGELUProjection](flextapes/gelu_mlp.py#L17-L18) | Recompute GELU when differentiating the following dense layer. | No |
| [RoundedGELU](flextapes/gelu_terms.py#L14-L15) | Recreate the rounding that occurs when JAX saves GELU intermediates. | No |
| [SaveErfGELUSlope](flextapes/gelu_erf.py#L9-L10) | Compute the slope of the error-function form of GELU in advance. | No |
| [SaveGELUCDF](flextapes/gelu_terms.py#L194-L195) | Save the multiplier that turns the input into GELU's output. | No |
| [SaveGELUCubicDerivative](flextapes/gelu_terms.py#L158-L159) | Save the slope of the cubic term inside GELU. | No |
| [SaveGELUTanh](flextapes/gelu_terms.py#L123-L124) | Save the output of tanh for the derivative of GELU. | No |
| [SaveGELUTanhCDF](flextapes/gelu_terms.py#L232-L233) | Save both the tanh output and the multiplier used by GELU. | No |
| [SeparateGELUBackward](flextapes/gelu_rewrites.py#L53-L54) | Keep GELU's forward and backward calculations separate. | No |
| [SquaredReLU](flextapes/squared_relu.py#L12-L13) | Reuses the ReLU output to compute the gradient of squared ReLU. | No |
| [SwiGLUWithJVP](flextapes/gated_swiglu.py#L140-L141) | Replay SwiGLU while preserving forward-mode differentiation. | No |

### Projections and shared weights

| FlexTape | What it does | On by default? |
| --- | --- | --- |
| [DecodeTileSums](flextapes/qkv_dense.py#L131-L132) | Project one token by summing groups of features in parallel. | No |
| [DenseRowsFirst](flextapes/qkv_dense.py#L58-L59) | Compute a biased dense layer with the weights on the left. | No |
| [FastReadWide](flextapes/qkv_read.py#L16-L17) | Use one matrix product for both halves of a gated layer. | No |
| [FastReadWideTiles](flextapes/qkv_read.py#L160-L161) | Split each dot product into pieces of up to 64 input features. | No |
| [FastReadWideVector](flextapes/qkv_read.py#L113-L114) | Compute each gate and output value as a sum of feature products. | No |
| [FlatBiasGradient](flextapes/bias.py#L99-L100) | Sum the bias gradient over all tokens in one reduction. | No |
| [JoinAllProducts](flextapes/schedule_parallel.py#L208-L209) | Group both branches for all three matrix products. | No |
| [JoinForwardAndInputs](flextapes/schedule_parallel.py#L145-L146) | Group the forward products and the two input gradients. | No |
| [JoinInputGradients](flextapes/schedule_parallel.py#L17-L18) | Compute the input gradients of two projections in one multiplication. | No |
| [JoinInputsAndWeights](flextapes/schedule_parallel.py#L176-L177) | Compute the shared weight gradient in one reduction. | No |
| [JointBiasGradient](flextapes/bias.py#L161-L162) | Compute the weight and bias gradients in one matrix multiplication. | No |
| [ReduceTokenProjection](flextapes/bias_projection.py#L172-L173) | Round each weight as it is read, then sum products along each row. | No |
| [ReverseTokenProjection](flextapes/bias_projection.py#L78-L79) | Read the weight matrix in its original orientation. | No |
| [ScaleFromWeight](flextapes/schedule_affine.py#L161-L162) | Compute the scale gradient from a single matrix of row products. | No |
| [ShareMLP](flextapes/schedule_prefix.py#L94-L95) | Share the feed-forward block at the start of identical branches. | No |
| [ShareNormalization](flextapes/schedule_prefix.py#L21-L22) | Compute a repeated RMS normalization once. | No |
| [ShareProjection](flextapes/schedule_prefix.py#L224-L225) | Project shared features once before the branches diverge. | No |
| [ShareSecondNormalization](flextapes/schedule_prefix.py#L194-L195) | Share the normalization after a shared feed-forward block. | No |
| [ShiftFromBias](flextapes/schedule_affine.py#L17-L18) | Recover the input shift gradient from the output bias gradient. | No |
| [SplitTokenProjection](flextapes/bias_projection.py#L116-L117) | Compute four partial dot products per score, then add them. | No |

### Rotary positions and attention heads

| FlexTape | What it does | On by default? |
| --- | --- | --- |
| [FlipHint](flextapes/rope_hint.py#L202-L203) | Broadcast cosine across each pair and use the original derivative. | No |
| [JoinedComplex](flextapes/rope.py#L318-L319) | Treat each pair as a complex number and multiply by cos(a) + i sin(a). | No |
| [JoinedHalves](flextapes/rope.py#L274-L275) | Split the two halves once for both queries and keys. | No |
| [JoinedRoll](flextapes/rope.py#L228-L229) | Use a circular shift to exchange rotary feature pairs. | No |
| [JoinedSwap](flextapes/rope.py#L187-L188) | Rotate the query and key heads together with a single reversal. | No |
| [JointHeadNorm](flextapes/rope_norm.py#L219-L220) | Normalize queries and keys in one operation. | No |
| [OrderedHint](flextapes/rope_hint.py#L81-L82) | Multiply both columns of each two-dimensional rotation separately. | No |
| [ReplayHeadNorm](flextapes/rope_norm.py#L96-L97) | Recompute each head's normalization separately in the backward pass. | No |
| [ReplayJointHeadNorm](flextapes/rope_norm.py#L261-L262) | Recompute the joint normalization in the backward pass. | No |
| [RetainHeadNorm](flextapes/rope_norm.py#L141-L142) | Save the inverse RMS instead of a full normalized tensor for reverse mode. | No |
| [RoundedHint](flextapes/rope_hint.py#L160-L161) | Round both products to their own precision before adding them. | No |
| [SeparateSwap](flextapes/rope.py#L139-L140) | Rotate queries and keys independently by reversing their feature halves. | No |
| [StackedHint](flextapes/rope_hint.py#L121-L122) | Repeat cosine to keep the coordinate gradients separate when summing over tokens. | No |
| [TransposeRotation](flextapes/rope_transpose.py#L12-L13) | Combine the two inverse rotations only when computing gradients. | No |

### Dropout and ranking

| FlexTape | What it does | On by default? |
| --- | --- | --- |
| [InvertOrder](flextapes/attention_order.py#L125-L126) | Recover descending ranks while preserving the original tie order. | No |
| [JointDropout](flextapes/attention_dropout.py#L15-L16) | Retain one decision for two consecutive dropout operations. | No |
| [MantissaGate](flextapes/attention_dropout.py#L128-L129) | Choose the same dropout mask using integer comparisons. | No |
| [RepeatJointDropout](flextapes/attention_dropout.py#L87-L88) | Share the dropout decision while preserving both selections. | No |
| [SelectAll](flextapes/attention_order.py#L173-L174) | Skip ranking when the requested output is every index in order. | No |
| [ShuffleRank](flextapes/attention_order.py#L77-L78) | Recover each item's rank without sorting twice. | No |

### Expert routing and projection

| FlexTape | What it does | On by default? |
| --- | --- | --- |
| [ActiveExperts](flextapes/gated_decode.py#L17-L18) | Read only the matrices chosen by the router. | No |
| [BroadcastExperts](flextapes/gated_decode.py#L189-L190) | Show every expert the short batch, then gather only requested outputs. | No |
| [CastSelected](flextapes/gated_decode.py#L253-L254) | Select expert weights before converting them to the activation dtype. | No |
| [CountWinners](flextapes/routemoe_single.py#L61-L62) | Count first-pass winners before applying the balancing bias. | No |
| [DotScaleDown](flextapes/gated_shared.py#L125-L126) | Recompute the shared projection for a rowwise dot product. | No |
| [LearnedScale](flextapes/gated_shared.py#L17-L18) | Keep one FP32 sigmoid per row to recover its value and slope. | No |
| [NormalizeSelectedScores](flextapes/routemoe_router.py#L237-L238) | Preserve probability ranking but normalize only the winning logits. | No |
| [ReplaySelectedScores](flextapes/routemoe_router.py#L104-L105) | Recompute softmax from the winning scores in backward. | No |
| [ReuseTopFourScores](flextapes/routemoe_router.py#L82-L83) | Reuse the four scores already found by a top-four router. | No |
| [ReuseTopScores](flextapes/routemoe_router.py#L15-L16) | Use top-k's values instead of gathering those values by index. | No |
| [SelectOne](flextapes/routemoe_single.py#L14-L15) | Find one winning expert using argmax for finite router scores. | No |
| [SingletonSoftmax](flextapes/routemoe_single.py#L114-L115) | Skip normalization for a single finite score. | No |
| [SparseFourProbabilityGradients](flextapes/routemoe_router.py#L297-L298) | Apply the sparse probability gradient to a top-four router. | No |
| [SparseProbabilityGradients](flextapes/routemoe_router.py#L265-L266) | Keep probability ranking and differentiate only selected weights. | No |
| [SparseScoreGradients](flextapes/routemoe_router.py#L209-L210) | Write score gradients for the chosen experts only. | No |
| [TiledScaleDown](flextapes/gated_shared.py#L234-L235) | Sum products in FP32 groups instead of using a batched dot. | No |

### Packing and combining expert outputs

Dropless routing gives every choice a row, even if every token selects the
same expert. [PermutedMatmul](flextapes/permute_project.py) reads those
rows for the input projections. [RestoredMatmul](flextapes/project_combine.py)
returns each answer to its token.

The rules below apply to custom graphs that reserve a fixed number of slots
per expert. [ActiveExperts](flextapes/gated_decode.py) and
[LastRouted](flextapes/generation_routing.py) recognize the same fixed slots
during decoding and prefill. They leave dropless routing alone.

| FlexTape | What it does | On by default? |
| --- | --- | --- |
| [ContractExpertRows](flextapes/routemoe_combine.py#L352-L353) | Contract the routing weights and expert rows with a batched dot. | No |
| [CountBeforeSort](flextapes/routemoe_pack.py#L244-L245) | Let the compiler count assignments while sorting them. | No |
| [ExpertWeightGradients](flextapes/routemoe_combine.py#L441-L442) | Compute weight gradients in expert order before returning to tokens. | No |
| [FillUnusedSlots](flextapes/routemoe_pack.py#L268-L269) | Use the gather's fill value to zero unoccupied slots. | No |
| [GatherBothWays](flextapes/routemoe_combine.py#L377-L378) | Read by token in forward and by expert in reverse. | No |
| [GatherTokenGradients](flextapes/routemoe_pack.py#L164-L165) | Gather rows in both directions and sum gradients per token. | No |
| [GatherTokens](flextapes/routemoe_pack.py#L17-L18) | Read tokens by expert slot instead of scattering them by token. | No |
| [MaskExpertRows](flextapes/routemoe_combine.py#L324-L325) | Mask dropped rows explicitly after gathering. | No |
| [ReadBlockedSlots](flextapes/routemoe_pack.py#L380-L381) | Invert the blockwise arrival counts to read rows by slot. | No |
| [ReadFirstArrivals](flextapes/routemoe_pack.py#L408-L409) | Use stable top-k on each expert's mask to find its earliest tokens. | No |
| [RegatherExpertRows](flextapes/routemoe_combine.py#L411-L412) | Read outputs again in backward instead of saving a copy. | No |
| [ScatterThenGather](flextapes/routemoe_pack.py#L191-L192) | Keep the forward scatter and gather token gradients. | No |
| [SortPackedChoices](flextapes/routemoe_pack.py#L217-L218) | Pack the expert and arrival numbers into one integer before sorting. | No |
| [SumBlockedRows](flextapes/routemoe_combine.py#L269-L270) | Compute each assignment's rank in blocks of 32. | No |
| [SumExpertRows](flextapes/routemoe_combine.py#L218-L219) | Read retained rows in token order and sum across choices. | No |
| [SumPackedRows](flextapes/routemoe_combine.py#L296-L297) | Sort a single integer encoding expert and arrival number. | No |
| [SumScannedRows](flextapes/routemoe_combine.py#L245-L246) | Count prior choices of each expert with a prefix sum. | No |
| [WriteBlockedSlots](flextapes/routemoe_pack.py#L324-L325) | Count arrivals in blocks before writing each slot once. | No |
| [WriteScannedSlots](flextapes/routemoe_pack.py#L353-L354) | Count arrivals with a prefix sum before writing each slot once. | No |
| [WriteUniqueSlots](flextapes/routemoe_pack.py#L296-L297) | Write each retained slot once and drop overflow writes. | No |

### Vocabulary projection and chunking

| FlexTape | What it does | On by default? |
| --- | --- | --- |
| [AlignTail](flextapes/unembed_projection.py#L261-L262) | Also skip unused token rows in the last projection. | No |
| [AlignVocabulary](flextapes/unembed_projection.py#L231-L232) | Pad the vocabulary to a multiple of 128 rows when needed. | No |
| [DelayProducts](flextapes/schedule_vocabulary.py#L31-L32) | Delay both vocabulary gradients until the backward pass. | No |
| [HighestPrecision](flextapes/unembed_layout.py#L151-L152) | Request JAX's highest dot precision for all three products. | No |
| [JoinChunks](flextapes/schedule_vocabulary.py#L281-L282) | Combine multiple vocabulary projections into one. | No |
| [RestoreProjection](flextapes/unembed_projection.py#L312-L313) | Keep the forward matrix size and align only the backward products. | No |
| [RestoreWeightGradient](flextapes/unembed_projection.py#L336-L337) | Keep the original matrix dimensions for the weight gradient. | No |
| [ReverseBoth](flextapes/unembed_layout.py#L126-L127) | Transpose both gradient products. | No |
| [ReverseFeatures](flextapes/unembed_layout.py#L80-L81) | Compute Wᵀ dZᵀ for the token feature gradient. | No |
| [ReverseGradients](flextapes/unembed_layout.py#L40-L41) | Choose which backward products place score gradients on the right. | No |
| [ReverseProjection](flextapes/unembed_layout.py#L14-L15) | Multiply the vocabulary weights by the transposed inputs, then transpose the result. | No |
| [ReverseWeights](flextapes/unembed_layout.py#L103-L104) | Multiply transposed inputs by score gradients to get the transposed weight gradient. | No |
| [ScaleFeatures](flextapes/schedule_vocabulary.py#L249-L250) | Scale the token features before computing the vocabulary gradient. | No |
| [ScaleScores](flextapes/schedule_vocabulary.py#L220-L221) | Apply the incoming loss multiplier once to vocabulary score gradients. | No |
| [SplitVocabulary](flextapes/unembed_layout.py#L206-L207) | Sum four partial feature gradients before rounding to the input dtype. | No |
| [TrimNormalizer](flextapes/unembed_projection.py#L286-L287) | Remove padded classes before computing the softmax denominator. | No |
| [UnrollChunks](flextapes/schedule_vocabulary.py#L310-L311) | Spell out the vocabulary products for each group of tokens. | No |
| [VocabularyProjection](flextapes/unembed_projection.py#L33-L34) | Share one tiled backward pass across vocabulary projection rules. | No |
| [WideFeatureGradient](flextapes/unembed_layout.py#L176-L177) | Round the feature gradient only after its matrix product returns. | No |

### Cross-entropy and softcapping

| FlexTape | What it does | On by default? |
| --- | --- | --- |
| [BlockLoss](flextapes/unembed_loss.py#L196-L197) | Merge log denominators from groups of 256 classes each. | No |
| [BoundedSoftcap](flextapes/unembed_softcap.py#L172-L173) | Skip the maximum subtraction for scores bounded by 64 in magnitude. | No |
| [CapMaximum](flextapes/unembed_softcap.py#L148-L149) | Take the maximum raw score, then apply the increasing softcap. | No |
| [CapTargetAndMaximum](flextapes/unembed_softcap.py#L248-L249) | Read both the maximum and the selected target before the softcap. | No |
| [CenteredPenalty](flextapes/unembed_loss.py#L368-L369) | Shift by the maximum when computing both the loss and penalty. | No |
| [GroupScores](flextapes/unembed_softcap.py#L273-L274) | Transform up to 1024 token rows at once and keep the original sum order. | No |
| [MaximumRelativeLoss](flextapes/unembed_loss.py#L172-L173) | Normalize each row relative to its maximum, then subtract the shifted target. | No |
| [PenalizedLoss](flextapes/unembed_loss.py#L325-L326) | Share a log denominator between cross-entropy and a squared penalty. | No |
| [ReplayBoundedProjection](flextapes/unembed_softcap.py#L352-L353) | Process a whole projection without subtracting the maximum. | No |
| [ReplayCappedProjection](flextapes/unembed_softcap.py#L324-L325) | Process one projection at a time and replay the cap for its gradient. | No |
| [ReplayGroup](flextapes/unembed_softcap.py#L298-L299) | Recompute the transformed scores for each enlarged group. | No |
| [ReplayTransform](flextapes/unembed_softcap.py#L222-L223) | Recompute transformed scores when differentiating the loss. | No |
| [SaveLossGradient](flextapes/unembed_loss.py#L299-L300) | Prepare the full score derivative while the probabilities are available. | No |
| [SaveNormalizer](flextapes/unembed_loss.py#L249-L250) | Keep the input and two scalars per row, then recompute probabilities. | No |
| [SaveNumerator](flextapes/unembed_loss.py#L275-L276) | Keep shifted exponentials and their sum until the backward pass. | No |
| [SavePenaltyGradient](flextapes/unembed_loss.py#L395-L396) | Save the combined score gradient for cross-entropy and its penalty. | No |
| [SaveProbabilities](flextapes/unembed_loss.py#L223-L224) | Save class probabilities for the backward pass. | No |
| [TargetRelativeLoss](flextapes/unembed_loss.py#L22-L23) | Subtract the selected score before computing the log denominator. | No |
| [TransformTarget](flextapes/unembed_softcap.py#L198-L199) | Read the target score before applying the pointwise transformation. | No |
| [TransformedProjection](flextapes/unembed_softcap.py#L25-L26) | Process scores in groups while keeping the transform local to each group. | No |

### Masked tokens and diffusion

| FlexTape | What it does | On by default? |
| --- | --- | --- |
| [BlockRows](flextapes/fusion_rows.py#L555-L556) | Drop whole groups of 32 ignored tokens. | No |
| [EarlyMaskedGather](flextapes/fusion_diffusion.py#L146-L147) | Mask the derivative of the gathered log probability. | No |
| [EarlyMaskedReplay](flextapes/fusion_diffusion.py#L169-L170) | Recompute probabilities for the inverse-noise-weighted loss. | No |
| [EarlyMaskedRows](flextapes/fusion_diffusion.py#L119-L120) | Compute gradients of the masked loss during the forward pass. | No |
| [EarlyRows](flextapes/fusion_rows.py#L221-L222) | Differentiate the chosen projection before leaving the branch. | No |
| [MaskedRows](flextapes/fusion_diffusion.py#L15-L16) | Skip unlabeled tokens when possible while counting every real token. | No |
| [OrderedRows](flextapes/fusion_rows.py#L250-L251) | Use one matrix product for all selected tokens. | No |
| [RankedRows](flextapes/fusion_rows.py#L416-L417) | Write labeled rows directly into a shorter matrix. | No |
| [ReplayRankedRows](flextapes/fusion_rows.py#L455-L456) | Recompute probabilities after writing each labeled row by rank. | No |
| [ReplayRows](flextapes/fusion_rows.py#L274-L275) | Rebuild probabilities when differentiating the selected rows. | No |
| [ReplaySequenceNoise](flextapes/fusion_diffusion.py#L195-L196) | Factor the noise weight out of each sequence's sum. | No |
| [ReplayShortNoise](flextapes/fusion_diffusion.py#L280-L281) | Score fewer rows and recompute probabilities in the backward pass. | No |
| [SelectedRows](flextapes/fusion_rows.py#L140-L141) | Project the labeled tokens in chunks, in their original order. | No |
| [SequenceRows](flextapes/fusion_rows.py#L305-L306) | Give each sequence its own fixed number of prediction slots. | No |
| [ShortSequenceNoise](flextapes/fusion_diffusion.py#L254-L255) | Score at most half of each sequence when all its labels fit. | No |
| [SuffixRows](flextapes/fusion_rows.py#L481-L482) | Pad the selected tokens with a suffix of ignored rows. | No |
| [TopRows](flextapes/fusion_rows.py#L526-L527) | Rank labeled positions ahead of ignored ones. | No |
| [WindowRows](flextapes/fusion_rows.py#L371-L372) | Read one contiguous window per sequence. | No |

### Selected tokens and final layers

| FlexTape | What it does | On by default? |
| --- | --- | --- |
| [EarlyGPTOnly](flextapes/fusion_final.py#L221-L222) | Compute the short MLP gradient and full vocabulary gradient together. | No |
| [EarlyGPTRows](flextapes/fusion_final.py#L162-L163) | Differentiate the selected GPT rows inside the projection branch. | No |
| [EarlyReplayGPTRows](flextapes/fusion_final.py#L276-L277) | Rebuild probabilities and finish GPT gradients in the chosen branch. | No |
| [GPTOnly](flextapes/fusion_final.py#L190-L191) | Skip ignored rows only in the last GPT feed-forward layer. | No |
| [GPTRows](flextapes/fusion_final.py#L112-L113) | Skip ignored rows in GPT's last MLP and vocabulary projection. | No |
| [GatedRows](flextapes/fusion_experts.py#L20-L21) | Evaluate the last gated feed-forward layer on supervised rows. | No |
| [JoinedGatedRows](flextapes/fusion_experts.py#L85-L86) | Read the selected features once for both input projections. | No |
| [JoinedReplayRows](flextapes/fusion_experts.py#L135-L136) | Join the input projections and recompute the gate during training. | No |
| [ReplayGPTRows](flextapes/fusion_final.py#L249-L250) | Rebuild class probabilities after pruning the last GPT layer. | No |
| [ReplayGatedHead](flextapes/fusion_experts.py#L164-L165) | Recompute both the gated activation and the selected probabilities. | No |
| [ReplayGatedRows](flextapes/fusion_experts.py#L110-L111) | Recompute the selected tokens' SiLU gate in the backward pass. | No |
| [ReplaySharedBoth](flextapes/fusion_experts.py#L322-L323) | Recover both sigmoid derivatives in the selected shared expert. | No |
| [ReplaySharedGate](flextapes/fusion_experts.py#L269-L270) | Rebuild the shared expert's inner gate for the selected tokens. | No |
| [ReplaySharedScale](flextapes/fusion_experts.py#L295-L296) | Save one learned sigmoid value per selected shared-expert row. | No |
| [SharedRows](flextapes/fusion_experts.py#L196-L197) | Keep every routing decision and shorten only the shared expert. | No |

### Policy losses and token probabilities

| FlexTape | What it does | On by default? |
| --- | --- | --- |
| [ActionRows](flextapes/fusion_policy.py#L15-L16) | Skip prompt tokens when computing the clipped PPO loss. | No |
| [Divergence](flextapes/unembed_distribution.py#L212-L213) | Compute teacher-to-student KL divergence using the expected score difference. | No |
| [Entropy](flextapes/unembed_distribution.py#L107-L108) | Compute categorical entropy from the expected score and log denominator. | No |
| [GlobalMaximum](flextapes/fusion_scores.py#L294-L295) | Split the vocabulary sum into independent groups of classes. | No |
| [LocalMaximum](flextapes/fusion_scores.py#L342-L343) | Normalize each vocabulary block as soon as its maximum is known. | No |
| [OnlineScores](flextapes/fusion_scores.py#L397-L398) | Update a running maximum and exponential sum one block at a time. | No |
| [RecomputeSelected](flextapes/fusion_scores.py#L111-L112) | Recompute the exponentials used to normalize the chosen score. | No |
| [ReplayActions](flextapes/fusion_policy.py#L181-L182) | Rebuild the policy probabilities while differentiating each action. | No |
| [ReplayDivergence](flextapes/unembed_distribution.py#L302-L303) | Recompute both KL derivatives during reverse-mode differentiation. | No |
| [ReplayEntropy](flextapes/unembed_distribution.py#L185-L186) | Recompute the expected score during reverse-mode differentiation. | No |
| [ReplayLocal](flextapes/fusion_scores.py#L368-L369) | Combine local sums, then use the global sum in the reverse pass. | No |
| [ReplayScores](flextapes/fusion_scores.py#L207-L208) | Store scores in their input dtype and rebuild the probabilities. | No |
| [SaveDivergenceGradients](flextapes/unembed_distribution.py#L274-L275) | Save both KL derivatives for reverse-mode differentiation. | No |
| [SaveEntropyGradient](flextapes/unembed_distribution.py#L158-L159) | Save the full entropy derivative for reverse-mode differentiation. | No |
| [SaveExponentials](flextapes/fusion_scores.py#L138-L139) | Reuse exponentials when differentiating one log probability. | No |
| [SelectActions](flextapes/fusion_policy.py#L157-L158) | Select each action's score before normalization. | No |
| [SelectFirst](flextapes/fusion_scores.py#L12-L13) | Subtract the log normalizer from just the chosen score. | No |
| [SelectFirstMasked](flextapes/fusion_scores.py#L86-L87) | Differentiate the selected score using a class mask. | No |
| [StableSumActions](flextapes/fusion_policy.py#L228-L229) | Keep precision when policy and reference probabilities nearly agree. | No |
| [SumActions](flextapes/fusion_policy.py#L205-L206) | Accumulate both terms of the action loss in a single sum. | No |
| [WeightedChange](flextapes/fusion_scores.py#L232-L233) | Subtract the probability-weighted change from the chosen change. | No |

### Generation

| FlexTape | What it does | On by default? |
| --- | --- | --- |
| [AxisRetained](flextapes/generation_mlp.py#L238-L239) | Keep a separate axis for the two final SwiGLU projections. | No |
| [FinalMixture](flextapes/generation_experts.py#L13-L14) | Select the last residual, routed update and shared update separately. | No |
| [JoinRetained](flextapes/generation_mlp.py#L199-L200) | Join the gate and expansion columns before the final SwiGLU. | No |
| [LastAddNorm](flextapes/generation_residual.py#L14-L15) | Select the last row in both branches before their final LayerNorm. | No |
| [LastBank](flextapes/generation_routing.py#L197-L198) | Evaluate every expert on final rows to avoid gathering large matrices. | No |
| [LastBankHistogram](flextapes/generation_routing.py#L269-L270) | Use per-prompt counts and evaluate every expert on the final rows. | No |
| [LastDense](flextapes/generation_residual.py#L96-L97) | Trim the projection that supplies both inputs to the final MLP. | No |
| [LastErfMLP](flextapes/generation_residual.py#L143-L144) | Evaluate the parallel MLP with the original erf-based GELU formula. | No |
| [LastExpertMatrices](flextapes/generation_routing.py#L336-L337) | Evaluate all experts on final rows while keeping the original scatter. | No |
| [LastExpertSlots](flextapes/generation_routing.py#L296-L297) | Keep the full expert computation and select just the final outputs. | No |
| [LastHistogram](flextapes/generation_routing.py#L235-L236) | Count requests per prompt before accumulating across prompts. | No |
| [LastInputRMS](flextapes/generation_cap.py#L119-L120) | Normalize just the final token before its squared ReLU layer. | No |
| [LastLayerNorm](flextapes/generation_residual.py#L188-L189) | Normalize only the row feeding the parallel MLP. | No |
| [LastMidpoint](flextapes/generation_cap.py#L44-L45) | Subtract the scaled intermediate activation at the requested position. | No |
| [LastPrepared](flextapes/generation_mlp.py#L14-L15) | Select the residual and normalized inputs before GPT's final MLP. | No |
| [LastPreparedGated](flextapes/generation_mlp.py#L71-L72) | Move the final slice before a SwiGLU update and weighted RMSNorm. | No |
| [LastRMS](flextapes/generation_cap.py#L16-L17) | Normalize the final token without a learned scale. | No |
| [LastResidual](flextapes/generation_residual.py#L49-L50) | Project and mask only the last row in the first residual branch. | No |
| [LastRouted](flextapes/generation_routing.py#L16-L17) | Apply just the experts selected by the last token of each prompt. | No |
| [LastShared](flextapes/generation_experts.py#L50-L51) | Apply the shared expert and its sigmoid gate to the final row only. | No |
| [LastSquaredMLP](flextapes/generation_cap.py#L81-L82) | Run the final squared-ReLU MLP on one token per sequence. | No |
| [PairHead](flextapes/generation_pair.py#L13-L14) | Score two tokens with one reduction over the vocabulary weights. | No |
| [SplitCap](flextapes/generation_cap.py#L144-L145) | Apply a score cap before concatenation so XLA can omit earlier scores. | No |
| [TrimRms](flextapes/generation_mlp.py#L111-L112) | Apply weighted RMSNorm to the last token alone. | No |

### Recurrent state updates

| FlexTape | What it does | On by default? |
| --- | --- | --- |
| [AffineUpdate](flextapes/qwen_products.py#L127-L128) | Compute each chunk's linear map and additive update before scanning. | No |
| [BatchBackward](flextapes/qwen_adjoint.py#L18-L19) | Defer independent products until all state gradients are available. | No |
| [FoldQueries](flextapes/qwen_products.py#L171-L172) | Move local contributions to the query and value operands. | No |
| [PackReadsAndWrites](flextapes/qwen_products.py#L72-L73) | Also multiply the query and key rows by the incoming state together. | No |
| [PackWrites](flextapes/qwen_products.py#L14-L15) | Multiply the error by both the write keys and the local weights at once. | No |
| [ReadPair](flextapes/qwen_cached.py#L230-L231) | Use one product to evaluate both the query and the key. | No |
| [ReadUpdated](flextapes/qwen_cached.py#L179-L180) | Apply the query to the new state, avoiding a separate similarity sum. | No |
| [ReadUpdatedOuter](flextapes/qwen_cached.py#L204-L205) | Read the new state after a broadcast rank-one write. | No |
| [Readout](flextapes/qwen_scan.py#L153-L154) | Batch the readout products after finishing all state updates. | No |
| [ReadoutBackward](flextapes/qwen_adjoint.py#L111-L112) | Batch gradients of the shorter state scan emitted by Readout. | No |
| [ReduceRows](flextapes/qwen_cached.py#L126-L127) | Read each state column by summing its products with a query or key. | No |
| [ReduceRowsOuter](flextapes/qwen_cached.py#L152-L153) | Also express the rank-one write as a broadcast product. | No |
| [ReplaySiLU](flextapes/qwen_projection.py#L73-L74) | Save the SiLU input and recompute the sigmoid and its derivative. | No |
| [ReplayWindows](flextapes/qwen_windows.py#L14-L15) | Rebuild the windows and ask JAX for the original convolution gradient. | No |
| [ShiftedWindows](flextapes/qwen_windows.py#L108-L109) | Shift the gradient for each filter coefficient directly into the history. | No |
| [TokenUpdate](flextapes/qwen_cached.py#L15-L16) | Define the single-token update shared by the cached state rules. | No |
| [UnrolledBackward](flextapes/qwen_adjoint.py#L87-L88) | Batch reverse products after Unroll. | No |
| [UnrolledPacked](flextapes/qwen_products.py#L99-L100) | Apply both row combinations after unrolling the scan. | No |
| [WideReadout](flextapes/qwen_products.py#L215-L216) | Combine queries and weights to compute the output and updated state together. | No |

### Linear systems

| FlexTape | What it does | On by default? |
| --- | --- | --- |
| [BlockBackward](flextapes/qwen_solve.py#L366-L367) | Use block substitution followed by a single transpose solve. | No |
| [BlockInverse](flextapes/qwen_blocks.py#L64-L65) | Assemble both diagonal inverses and the lower-left block before applying them. | No |
| [BlockSubstitution](flextapes/qwen_solve.py#L258-L259) | Solve two smaller systems in sequence. | No |
| [DiagonalSolves](flextapes/qwen_blocks.py#L8-L9) | Apply diagonal inverses separately without forming the full inverse. | No |
| [FiniteInverse](flextapes/qwen_blocks.py#L108-L109) | Use matrix products instead of triangular solves inside small diagonal blocks. | No |
| [InverseBackward](flextapes/qwen_solve.py#L285-L286) | Use the inverse only when calculating the gradients. | No |
| [InverseSolve](flextapes/qwen_solve.py#L193-L194) | Use one inverse for both the solution and its derivative. | No |
| [RecomputeSolution](flextapes/qwen_solve.py#L340-L341) | Solve the system again during backpropagation to avoid saving the solution. | No |
| [RightBackward](flextapes/qwen_solve.py#L313-L314) | Solve from the right only when calculating the gradients. | No |
| [RightSolve](flextapes/qwen_solve.py#L220-L221) | Let the solver read the right-hand sides as rows. | No |
| [SharedSolve](flextapes/qwen_solve.py#L167-L168) | Combine the two changes to the system before solving for the change in its solution. | No |

### Image and stochastic depth

| FlexTape | What it does | On by default? |
| --- | --- | --- |
| [ConditionalMLP](flextapes/image/stochastic_depth.py#L16-L17) | Compute a residual branch only for the surviving samples. | No |
| [DecoderInput](flextapes/image/restore.py#L12-L13) | Write encoded patches directly over copies of the shared mask token. | No |
| [GatherCoordinates](flextapes/image/rope_multiaxis.py#L85-L86) | Choose a coordinate for each frequency by indexing the three channels. | No |
| [GatherProjection](flextapes/image/patches.py#L142-L143) | Project only patches the encoder will keep. | No |
| [RepeatCoordinates](flextapes/image/rope_multiaxis.py#L177-L178) | Repeat each triple of coordinates and append time for leftover pairs. | No |
| [SelectAngles](flextapes/image/rope_multiaxis.py#L221-L222) | Select angles after multiplying every coordinate by every frequency. | No |
| [SelectCoordinates](flextapes/image/rope_multiaxis.py#L127-L128) | Select one coordinate per angle before converting positions to floating point. | No |
| [SortedSurvivors](flextapes/image/stochastic_depth.py#L119-L120) | Project only survivors, keeping them in the original batch order. | No |
| [StridedAngles](flextapes/image/rope_multiaxis.py#L266-L267) | Multiply each coordinate by only its own frequencies. | No |
| [UniquePatches](flextapes/image/patches.py#L71-L72) | Gather the visible patches without allowing duplicate destinations. | No |
| [VisibleTop](flextapes/image/patches.py#L12-L13) | Select only the visible quarter of a masked image. | No |




