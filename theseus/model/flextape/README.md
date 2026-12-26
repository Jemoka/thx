# FlexTape

![Flex Tape](https://i.kym-cdn.com/photos/images/original/001/630/235/7b2.gif)

> That's alotta peephole optimizations!

Don't like the compiler? Fuck the compiler! You do it then. Oh? You are too lazy to do it? Fine! I'll try my best to find it and do it for you!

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

## Warning
**FlexTape compares only the forward computation by default.**
Two functions can return identical values and define different gradients.
JAX differentiates the replacement, including any custom derivative on
`run`. Override `FlexTape.equivalent` if your rule needs stricter checks.

Use `hole(f(x))` to prevent every rule from rewriting `f(x)`.
Gradients still pass through `hole`.

## FlexTapes

| FlexTape | What it does | On by default? |
| --- | --- | --- |
| [ChunkedUnembed](flextapes/unembed.py) | Computes vocabulary scores and cross-entropy in chunks to save memory. | Yes |
| [SquaredReLU](flextapes/squared_relu.py) | Reuses the ReLU output to compute the gradient of squared ReLU. | No |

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

#### Write a matcher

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

### Try squared ReLU

The built-in rule is opt-in because benchmarks showed no consistent
throughput gain. Run this example on its own.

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

### Choose which rules to apply

Theseus applies the registered rules in its training and evaluation
forward passes. For a standalone function, `@slap` and
`@slap(tapes=None)` both use the registry. Pass a list of rule classes
to skip registry discovery. An empty list disables rewriting for that call.

```python
only_relu = slap(loss, tapes=[SquaredReLU])
original = slap(loss, tapes=[])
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

### Return more than one array

A rule can return several arrays in a tuple, list or dictionary.
For example, `match` can return both the logits and their mean loss.
The visitor checks that the loss uses those same logits. It calls
`run` once and connects each result to its original users.

Return the same structure, shapes and dtypes from both methods.
If a caller only uses the loss, JAX can discard the logits output.
