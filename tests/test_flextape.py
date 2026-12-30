"""Check FlexTape before differentiation and after lowering."""

from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend import core

from theseus.model.flextape import FlexTape, hole, slap, trace
from theseus.model.flextape.flextapes import SquaredReLU
from theseus.model.flextape.visitor import Visitor

X = jnp.array([-2., 0., 3.])


def _ops(fn):
    """List the operations that remain after FlexTape rewrites the function."""
    program, _ = trace(fn, X)
    return [eq.primitive.name for eq in program.jaxpr.eqns]


def _lower(fn):
    """Give both functions the same name so their StableHLO can be compared."""
    return jax.jit(lambda x: fn(x)).lower(X).as_text()


def test_gelu_replay():
    """Check that replay saves only x and preserves a weighted GELU gradient."""
    x = jnp.linspace(-5, 5, 60, dtype=jnp.bfloat16).reshape(2, 3, 10)
    grad = jnp.flip(x, axis=-1)
    replay = slap(jax.nn.gelu)
    program, _ = trace(jax.nn.gelu, x)
    assert [eq.primitive.name for eq in program.jaxpr.eqns] == ["custom_vjp_call"]

    expected, original_backward = jax.vjp(jax.jit(jax.nn.gelu), x)
    actual, replay_backward = jax.vjp(jax.jit(replay), x)
    saved = jax.tree.leaves(replay_backward)
    assert len(saved) == 1
    np.testing.assert_array_equal(saved[0], x)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(replay_backward(grad)[0], original_backward(grad)[0])


def test_gelu_replay_scope():
    """Replay approximate GELU on vectors and matrices, leaving exact GELU alone."""
    for x in (X, X[None, :].astype(jnp.float16)):
        program, _ = trace(jax.nn.gelu, x)
        assert [eq.primitive.name for eq in program.jaxpr.eqns] == ["custom_vjp_call"]
        exact, _ = trace(lambda a: jax.nn.gelu(a, approximate=False), x)
        assert all(eq.primitive.name != "custom_vjp_call" for eq in exact.jaxpr.eqns)


def test_squared_relu_opt_in():
    """Compare the compiled function and gradient with a handwritten replacement."""
    assert _ops(SquaredReLU.match) == ["custom_jvp_call", "square"]
    assert _lower(slap(SquaredReLU.match, tapes=[SquaredReLU])) == _lower(SquaredReLU.run)
    loss = slap(lambda x: SquaredReLU.match(x).sum(), tapes=[SquaredReLU])
    np.testing.assert_array_equal(jax.jit(jax.grad(loss))(X), [0., 0., 6.])


def test_squared_relu_vjp():
    """Check the slope at zero and scale each gradient by a different weight."""
    def backward(x, grad):
        """Apply the rewritten pullback to a nonuniform incoming gradient."""
        _, pullback = jax.vjp(slap(SquaredReLU.match, tapes=[SquaredReLU]), x)
        return pullback(grad)[0]

    for dtype in (jnp.float32, jnp.bfloat16, jnp.float16):
        x = jnp.array([-3., -0., 0., 0.5, 2.], dtype)
        grad = jnp.array([1., -2., 3., -4., 5.], dtype)
        expected = jax.vjp(SquaredReLU.match, x)[1](grad)[0]
        actual = jax.jit(backward)(x, grad)
        assert actual.dtype == dtype
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual, [0., 0., 0., -4., 20.])


@patch("theseus.model.flextape.engine.FLEXTAPES", {"squared_relu": SquaredReLU})
def test_hole():
    """Protect one use of a shared value while replacing another."""
    def shared(x):
        """Use the same square on both sides of a hole."""
        y = SquaredReLU.match(x)
        return hole(y), y

    ops = _ops(shared)
    assert ops.count("square") == ops.count("custom_vjp_call") == 1
    assert "custom_vjp_call" not in _ops(lambda x: hole(SquaredReLU.match(x)))
    assert "custom_vjp_call" not in _ops(lambda x: jnp.square(hole(jax.nn.relu(x))))
    assert _lower(lambda x: hole(x)) == _lower(lambda x: x)
    np.testing.assert_array_equal(jax.vmap(jax.grad(hole))(X), jnp.ones_like(X))
    actual = jax.jit(slap(shared))(X)
    np.testing.assert_array_equal(actual[0], actual[1])


def test_rule_order_and_literals():
    """Let later rules see earlier replacements and distinguish literal values."""
    class Double(FlexTape):
        NICE = 10
        match = staticmethod(lambda x: x + x)
        run = staticmethod(lambda x: x * 2)

    class Twice(FlexTape):
        match = staticmethod(lambda x: x * 2)
        run = staticmethod(lambda x: x + x)

    with patch("theseus.model.flextape.engine.FLEXTAPES", {"a": Double, "b": Twice}):
        assert _ops(lambda x: x * 2) == ["mul"]
        assert _ops(lambda x: x + 1) == ["add"]
    with patch("theseus.model.flextape.engine.FLEXTAPES", {"b": Twice}):
        assert _ops(lambda x: (x * 2, x * 3, x * 2)) == ["add", "mul", "add"]


def test_nested_integer_literals_match_by_value():
    """Recognize the same divisor across separate traces of a jitted function."""
    def trace_division(divisor):
        divide = jax.jit(lambda x: x // divisor)
        return jax.make_jaxpr(divide)(jnp.int32(9)).eqns[0]

    pattern = trace_division(2)
    assert FlexTape.equivalent(pattern, trace_division(2))
    assert not FlexTape.equivalent(pattern, trace_division(3))


def test_custom_gradient():
    """Use the replacement's custom gradient only when the function is staged."""
    replacement = jax.custom_vjp(lambda x: x * x)
    replacement.defvjp(lambda x: (x * x, None), lambda _, g: (7 * g,))

    class Square(FlexTape):
        match = staticmethod(jnp.square)
        run = staticmethod(replacement)

    with patch("theseus.model.flextape.engine.FLEXTAPES", {"square": Square}):
        loss = slap(lambda x: jnp.square(x))
        assert loss(3.) == 9.
        assert jax.grad(loss)(3.) == 6.
        assert jax.jit(jax.grad(loss))(3.) == 7.
        assert jax.jit(jax.grad(slap(lambda x: hole(jnp.square(x)))))(3.) == 6.


def test_override():
    """Allow a rule to reject custom derivatives while retaining standard checks."""
    class Strict(SquaredReLU):
        @classmethod
        def equivalent(cls, pattern, candidate):
            """Reject operations that define a custom JVP.

            Args:
                pattern: The operation from match.
                candidate: The operation from the function being rewritten.

            Returns:
                Whether the operation can participate in a replacement.
            """
            return (super().equivalent(pattern, candidate)
                    and candidate.primitive is not core.primitives.custom_jvp_call_p)

    with patch("theseus.model.flextape.engine.FLEXTAPES", {"strict": Strict}):
        assert _ops(SquaredReLU.match) == ["custom_jvp_call", "square"]


def test_inputs_and_outputs():
    """Preserve static arguments, nested outputs, and values shared across uses."""
    @slap(tapes=[SquaredReLU])
    def model(data, *, enabled):
        """Return both activations when the caller enables the second output."""
        y = jax.nn.relu(data["x"])
        return (y, {"z": jnp.square(y)}) if enabled else (y, None)

    actual = jax.jit(model, static_argnames="enabled")({"x": X}, enabled=True)
    np.testing.assert_array_equal(actual[0], [0., 0., 3.])
    np.testing.assert_array_equal(actual[1]["z"], [0., 0., 9.])


def test_nested_inputs():
    """Distinguish two nested calculations that read their arguments differently."""
    class Difference(FlexTape):
        match = staticmethod(jax.jit(lambda x, y: x - y))
        run = staticmethod(lambda x, y: x + (-y))

    swapped = jax.jit(lambda x, y: y - x)
    with patch("theseus.model.flextape.engine.FLEXTAPES", {"difference": Difference}):
        assert _ops(lambda x: Difference.match(x, -x)) == ["neg", "neg", "add"]
        assert _ops(lambda x: swapped(x, -x)) == ["neg", "jit"]


def test_forward_only():
    """Match identical forward computations even when their derivatives differ."""
    def custom_square(scale):
        """Give the same square operation two deliberately different gradients."""
        f = jax.custom_jvp(lambda x: jnp.square(x))
        f.defjvp(lambda p, t: (f(*p), scale * t[0]))
        return f

    class CustomSquare(FlexTape):
        match = staticmethod(custom_square(5))
        run = staticmethod(lambda x: x * x)

    original = custom_square(10)
    with patch("theseus.model.flextape.engine.FLEXTAPES", {"custom": CustomSquare}):
        assert _ops(original) == ["mul"]
        assert jax.jit(jax.grad(slap(original)))(3.) == 6.
        protected = slap(lambda x: hole(original(x)))
        assert jax.jit(jax.grad(protected))(3.) == 10.


def test_repeated_argument():
    """Only match x * x when both operands refer to the same value."""
    class Square(FlexTape):
        match = staticmethod(lambda x: x * x)
        run = staticmethod(jnp.square)

    with patch("theseus.model.flextape.engine.FLEXTAPES", {"square": Square}):
        assert _ops(lambda x: (x * x, x * (-x))) == ["square", "neg", "mul"]


def test_side_effect():
    """Preserve a callback exactly once when its input also feeds a hole."""
    seen = []

    @slap(tapes=[SquaredReLU])
    def model(x):
        """Record the input before returning its protected and rewritten squares."""
        y = SquaredReLU.match(x)
        jax.debug.callback(seen.append, y, ordered=True)
        return hole(y), y

    jax.block_until_ready(jax.jit(model)(X))
    jax.effects_barrier()
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], [0., 0., 9.])


def test_additional_rules():
    """Try registered and extra rules once each, even if the lists overlap."""
    class Square(FlexTape):
        match = staticmethod(jnp.square)
        run = staticmethod(lambda x: x * x)

    class Double(FlexTape):
        match = staticmethod(lambda x: x + x)
        run = staticmethod(lambda x: 2 * x)

    def model(x):
        """Give each rule a separate expression to replace."""
        return jnp.square(x), x + x

    with patch("theseus.model.flextape.engine.FLEXTAPES", {"square": Square}):
        for tapes in (None, []):
            assert _lower(slap(model, tapes=tapes)) == _lower(lambda x: (x * x, x + x))
        assert _lower(slap(tapes=[Double])(model)) == _lower(lambda x: (x * x, 2 * x))
        assert _lower(slap(model, default=False, tapes=[Double])) == _lower(
            lambda x: (jnp.square(x), 2 * x)
        )
        extras = [Double, Square, Double]
        with patch("theseus.model.flextape.engine.Visitor", wraps=Visitor) as visitor:
            trace(model, X, tapes=extras)
            assert [call.args[0] for call in visitor.call_args_list] == [Square, Double]


def test_explicit_rules():
    """Skip registry discovery when the caller disables defaults."""
    @slap(default=False, tapes=[SquaredReLU])
    def selected(x):
        """Use only the squared ReLU rule for this function."""
        return jnp.square(jax.nn.relu(x))

    with patch("theseus.model.flextape.engine.FLEXTAPES", None):
        assert _lower(selected) == _lower(SquaredReLU.run)
        assert slap(SquaredReLU.match, default=False) is SquaredReLU.match
        assert slap(default=False, tapes=[])(SquaredReLU.match) is SquaredReLU.match
        original, _ = trace(SquaredReLU.match, X, default=False)
        assert original.jaxpr.eqns[-1].primitive.name == "square"


@patch("theseus.model.flextape.engine.FLEXTAPES", {"squared_relu": SquaredReLU})
def test_training_and_evaluation_forward():
    """Check both forward methods without decorating the model itself."""
    from types import SimpleNamespace
    from theseus.inference.base import InferenceJob
    from theseus.training.base import BaseTrainer

    def apply(variables, x, y, *, mutable=None, **kwargs):
        """Model the two return formats used by Flax for mutable variables."""
        logits = jnp.square(jax.nn.relu(x))
        outputs = logits, logits.sum()
        return (outputs, {}) if mutable else outputs

    state = SimpleNamespace(apply_fn=apply)
    train = lambda x: BaseTrainer.forward(
        state, {}, {"x": x, "y": x, "padding_mask": None}
    )[0]
    evaluate = lambda x: InferenceJob.forward(state, {}, (x, x, None))[0]
    for forward in (train, evaluate):
        assert _lower(forward) == _lower(SquaredReLU.run)
        np.testing.assert_array_equal(jax.jit(forward)(X), [0., 0., 9.])


def test_multiple_outputs_share_one_replacement():
    """Replace the square and its sum together, even when only the sum survives."""
    class SquareAndSum(FlexTape):
        @staticmethod
        def match(x):
            """Return the square and its sum."""
            y = jnp.square(x)
            return {"terms": y, "total": (y.sum(), None)}

        @staticmethod
        def run(x):
            """Use one multiplication for both results."""
            y = x * x
            return {"terms": y, "total": (y.sum(), None)}

    def model(x):
        """Use the sum and squared values in a different order."""
        y = jnp.square(x)
        return y.sum(), y, hole(y)

    program, _ = trace(model, X, tapes=[SquareAndSum])
    ops = [e.primitive.name for e in program.jaxpr.eqns]
    assert ops.count("mul") == ops.count("square") == ops.count("reduce_sum") == 1
    optimized = slap(model, tapes=[SquareAndSum])
    for actual, expected in zip(jax.jit(optimized)(X), model(X), strict=True):
        np.testing.assert_array_equal(actual, expected)
    loss = slap(lambda x: jnp.square(x).sum(), tapes=[SquareAndSum])
    assert "stablehlo.multiply" in _lower(loss)
    np.testing.assert_array_equal(jax.jit(jax.grad(loss))(X), 2 * X)


def test_sibling_outputs_use_the_same_input():
    """Reject partial matches and avoid mixing results from different inputs."""
    class Pair(FlexTape):
        match = staticmethod(lambda x: (jnp.square(x), x + x))
        run = staticmethod(lambda x: (x * x, 2 * x))

    for fn, count in [(lambda x: (jnp.square(x), x + x), 2),
                      (lambda x: (jnp.square(-x), x + x), 0),
                      (lambda x: jnp.square(x), 0)]:
        program, _ = trace(fn, X, tapes=[Pair])
        assert sum(e.primitive.name == "mul" for e in program.jaxpr.eqns) == count


def test_multi_result_primitive():
    """Keep the indices paired with the values from the same top_k call."""
    class Top(FlexTape):
        match = staticmethod(lambda x: jax.lax.top_k(x, 2))
        run = staticmethod(lambda x: jax.lax.top_k(x + 0, 2))

    for fn in (Top.match, lambda x: Top.match(x)[1]):
        program, _ = trace(fn, X, tapes=[Top])
        assert [e.primitive.name for e in program.jaxpr.eqns] == ["add", "top_k"]
        np.testing.assert_array_equal(jax.jit(slap(fn, tapes=[Top]))(X), fn(X))


def test_replacement_output_contract():
    """Reject a changed container, a changed shape or a changed dtype."""
    import pytest

    for run in (lambda x: [x * x, -x], lambda x: (x * x, x[:1]),
                lambda x: (x * x, x.astype(jnp.int32))):
        class Invalid(FlexTape):
            match = staticmethod(lambda x: (jnp.square(x), -x))

        Invalid.run = staticmethod(run)
        with pytest.raises(TypeError, match="changed the output"):
            trace(Invalid.match, X, tapes=[Invalid])


def test_shared_intermediate_is_not_a_conflict():
    """Both branches can match the same square. Keep it for any other reader."""
    class ScaleSquare(FlexTape):
        match = staticmethod(lambda x, scale: jnp.square(x) * scale)
        run = staticmethod(lambda x, scale: (x * x) * scale)

    for keep_square in (False, True):
        def branches(x):
            squared = jnp.square(x)
            results = squared * x, squared * (x + 1)
            return (*results, squared) if keep_square else results

        graph, _ = trace(branches, X, tapes=[ScaleSquare], default=False)
        ops = [eq.primitive.name for eq in graph.eqns]
        assert ops.count("square") == int(keep_square)
        assert ops.count("mul") == 4
        optimized = slap(branches, tapes=[ScaleSquare], default=False)
        actual = jax.jit(jax.value_and_grad(lambda x: sum(optimized(x)).sum()))(X)
        expected = jax.value_and_grad(lambda x: sum(branches(x)).sum())(X)
        for value, reference in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(value, reference)


def test_match_cannot_consume_a_replaced_operation():
    """A second double negation can follow the first, but cannot overlap it."""
    class DoubleNegation(FlexTape):
        match = staticmethod(lambda x: -(-x))
        run = staticmethod(jax.lax.optimization_barrier)

    def chain(x):
        twice = -(-x)
        third = -twice
        return twice, third, -third

    graph, _ = trace(chain, X, tapes=[DoubleNegation], default=False)
    assert [eq.primitive.name for eq in graph.eqns] == [
        "optimization_barrier", "neg", "optimization_barrier"
    ]


def test_later_match_cannot_replace_an_earlier_intermediate():
    """A second pair cannot replace a square inside the first pair's sine."""
    class Pair(FlexTape):
        match = staticmethod(lambda x, y: (jnp.square(x), jnp.sin(jnp.square(y)) + x))
        run = staticmethod(lambda x, y: (x * x, jnp.sin(y * y) + x))

    def pairs(x, y, z):
        a = jnp.square(x)
        b = jnp.square(y)
        return a, b, jnp.sin(b) + x, jnp.sin(jnp.square(z)) + y

    graph, _ = trace(pairs, X, X, X, tapes=[Pair], default=False)
    ops = [eq.primitive.name for eq in graph.eqns]
    assert ops.count("mul") == 2
    assert ops.count("square") == 2
