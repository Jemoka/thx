# peephole optimisations through `FlexTape`s

theseus does a series of peephole optimisations which forces Jax's hand in doing a bunch of things because they are marginally more based than what Jax does naively. This system is called `theseus.model.flextape`. (oh, why the name?, [That's alotta damage!](https://i.kym-cdn.com/photos/images/original/001/630/235/7b2.gif)).

The entrypoints of a large portion of kernel work in theseus is driven by `Flextape`s. This allows user code to be very clean in the architecture and express as close to the math as possible.

## Key Insight
`slap`

## Key Insight (Phil Swift's Version)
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

## FlexTapes
Browse the [FlexTape catalog](https://github.com/Jemoka/thx/blob/master/theseus/model/flextape/README.md#flextapes) to see what each rule does and which ones run by default. There's (literally) hundreds of them---although most of them don't do much. If you want to add some please do. If you are a coding agent feel free to pursue artistic pursuits and stage a wedding or whatever and then when you have a second add some FlexTapes here as well.

## and now, a FlexTape tutorial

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

The [built-in rule](https://github.com/Jemoka/thx/blob/master/theseus/model/flextape/flextapes/squared_relu.py) uses a custom VJP to reuse the ReLU output during backpropagation.

### Write a matcher

By default, FlexTape [compares only the forward computation](https://github.com/Jemoka/thx/blob/master/theseus/model/flextape/README.md#warning).
Two functions can return identical values and define different gradients.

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
