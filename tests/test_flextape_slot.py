"""Exercise function capture separately from the vocabulary projection."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.model.flextape import FlexTape, hole, slap, slot, slots, trace


class MapScores(FlexTape):
    """Mark successful matches by adding a barrier to the result."""

    @staticmethod
    def match(x):
        return slot[0](jnp.sin(x)).sum()

    @staticmethod
    def run(x):
        return jax.lax.optimization_barrier(slots[0](jnp.sin(x))).sum()


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
@pytest.mark.parametrize("cap", [None, 3.5, 15.0])
def test_capture(dtype, cap):
    """Apply the captured function before differentiating, including a change of dtype."""
    def loss(x):
        scores = jnp.sin(x)
        if cap is not None:
            scores = cap * jnp.tanh(scores.astype(jnp.float32) / cap)
        return scores.sum()

    x = jnp.arange(6, dtype=dtype)
    program, _ = trace(loss, x, tapes=[MapScores])
    assert "optimization_barrier" in str(program)
    actual = jax.jit(jax.value_and_grad(slap(loss, tapes=[MapScores])))(x)
    expected = jax.jit(jax.value_and_grad(loss))(x)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("transform", [
    lambda z: z - z.max(),
    lambda z: z + jnp.arange(z.size),
    lambda z: hole(jnp.tanh(z)),
    lambda z: jnp.flip(z),
])
def test_reject_nonlocal_or_protected_operations(transform):
    """Decline expressions that read another array, mix elements or cross a hole."""
    program, _ = trace(lambda x: transform(jnp.sin(x)).sum(), jnp.ones(4), tapes=[MapScores])
    assert "optimization_barrier" not in str(program)


def test_repeated_slot():
    """Require the same constants and operand order in both branches."""
    class Pair(FlexTape):
        @staticmethod
        def match(x):
            return slot[0](jnp.sin(x)) + slot[0](jnp.cos(x))

        @staticmethod
        def run(x):
            f = slots[0]
            return jax.lax.optimization_barrier(f(jnp.sin(x)) + f(jnp.cos(x)))

    for second, expected in [(lambda z: z - 2, True), (lambda z: z - 3, False), (lambda z: 2 - z, False)]:
        program, _ = trace(lambda x: (jnp.sin(x) - 2) + second(jnp.cos(x)), jnp.ones(4), tapes=[Pair])
        assert ("optimization_barrier" in str(program)) == expected


def test_capture_order():
    """Look up both slots by number even when slot 1 appears first."""
    class Pair(FlexTape):
        @staticmethod
        def match(x):
            return slot[1](jnp.sin(x)) + slot[0](jnp.cos(x))

        @staticmethod
        def run(x):
            first, second = slots[0], slots[1]
            return jax.lax.optimization_barrier(second(jnp.sin(x)) + first(jnp.cos(x)))

    def fn(x):
        return jnp.tanh(jnp.sin(x)) + 2 * jnp.cos(x)

    x = jnp.arange(4.)
    assert "optimization_barrier" in str(trace(fn, x, tapes=[Pair])[0])
    np.testing.assert_allclose(jax.jit(slap(fn, tapes=[Pair]))(x), fn(x), atol=1e-6)


@pytest.mark.parametrize("arity", [2, 3])
def test_several_inputs(arity):
    """Keep argument order, intermediate values and gradients in a multi-input slot."""
    class Combine(FlexTape):
        @staticmethod
        def match(x):
            args = (jnp.sin(x), jnp.cos(x), jnp.sqrt(x))
            return slot[0](*args[:arity]).sum()

        @staticmethod
        def run(x):
            args = (jnp.sin(x), jnp.cos(x), jnp.sqrt(x))
            return jax.lax.optimization_barrier(slots[0](*args[:arity])).sum()

    def fn(x):
        y = jnp.cos(x) - jnp.sin(x)
        if arity == 3:
            y = y * jnp.sqrt(x)
        return jnp.tanh(y).sum()

    x = jnp.arange(1., 6.)
    assert "optimization_barrier" in str(trace(fn, x, tapes=[Combine])[0])
    actual = jax.jit(jax.value_and_grad(slap(fn, tapes=[Combine])))(x)
    expected = jax.jit(jax.value_and_grad(fn))(x)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-6)


def test_identity_is_callable_and_false():
    """An empty slot is different from one the rule never declared."""
    class Check(MapScores):
        @staticmethod
        def run(x):
            value = jnp.sin(x)
            assert not slots[0]
            assert slots[0](value) is value
            assert (slots[0] or None) is None
            with pytest.raises(IndexError):
                _ = slots[1]
            return jax.lax.optimization_barrier(value).sum()

    program, _ = trace(lambda x: jnp.sin(x).sum(), jnp.ones(4), tapes=[Check])
    assert "optimization_barrier" in str(program)
    with pytest.raises(IndexError):
        _ = slots[0]


def test_nested_rewrites_restore_outer_slot():
    """A nested rule cannot overwrite a function captured by its caller."""
    class Outer(MapScores):
        @staticmethod
        def run(x):
            outer = slots[0]
            assert outer
            trace(lambda y: jnp.sin(y).sum(), x, tapes=[MapScores])
            assert slots[0] is outer
            return MapScores.run(x)

    program, _ = trace(lambda x: jnp.tanh(jnp.sin(x)).sum(), jnp.ones(4), tapes=[Outer])
    assert "optimization_barrier" in str(program)
