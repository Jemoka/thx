"""Exercise recursive FlexTape matching inside JAX computations."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.extend import core
from jax.sharding import PartitionSpec as P

from theseus.model.flextape import FlexTape, hole, slap, slot, slots, trace
from theseus.model.flextape.visitor import Visitor


class Multiply(FlexTape):
    """Make a replacement easy to see in the Jaxpr."""

    match = staticmethod(jnp.square)
    run = staticmethod(lambda x: x * x)


def operations(program):
    """List operations inside the traced function, including nested bodies."""
    for eq in program.eqns:
        yield eq.primitive.name
        for child in jax.tree.leaves(eq.params):
            if isinstance(child, (core.ClosedJaxpr, core.Jaxpr)):
                yield from operations(child)


def test_checkpoint_inside_jit_and_map():
    """Keep the caller's checkpoint settings and the default GELU gradient."""
    policy = jax.checkpoint_policies.dots_saveable
    inner = jax.checkpoint(jax.nn.gelu, prevent_cse=False, policy=policy)

    @jax.jit
    def compute(x):
        return jax.lax.map(inner, x)

    x = jnp.arange(12, dtype=jnp.float32).reshape(3, 4) - 4
    program, _ = trace(compute, x)
    jit, = program.eqns
    scan, = jit.params["jaxpr"].eqns
    checkpoint, = scan.params["jaxpr"].eqns
    assert checkpoint.params["policy"] is policy
    assert checkpoint.params["prevent_cse"] is False
    assert checkpoint.params["differentiated"] is False
    assert list(operations(checkpoint.params["jaxpr"]))[0] == "custom_vjp_call"

    expected = jax.value_and_grad(lambda x: compute(x).sum())(x)
    taped = slap(compute)
    actual = jax.jit(jax.value_and_grad(lambda x: taped(x).sum()))(x)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


def test_loop_condition_body_and_branches():
    """Visit the loop test, the update and both branches independently."""
    def loop(x):
        def advance(y):
            return jax.lax.cond(y > 0, jnp.square, lambda z: -jnp.square(z), y)

        return jax.lax.while_loop(lambda y: jnp.square(y) < 64, advance, x)

    program, _ = trace(loop, 2., default=False, tapes=[Multiply])
    assert list(operations(program)).count("mul") == 3
    assert "square" not in operations(program)
    run = jax.jit(slap(loop, default=False, tapes=[Multiply]))
    assert run(2.) == 16
    assert run(-2.) == -16


@pytest.mark.parametrize("check_vma", [False, True])
def test_collective_inside_shard_map_and_scan(check_vma):
    """Keep the mesh axis bound while rewriting the local scan."""
    mesh = jax.make_mesh((jax.device_count(),), ("data",), axis_types=(jax.sharding.AxisType.Auto,))

    @jax.shard_map(mesh=mesh, in_specs=P("data"), out_specs=P("data"), check_vma=check_vma)
    def project(x):
        return jax.lax.map(lambda row: jax.lax.psum(jnp.square(row), "data"), x)

    x = jnp.arange(6 * mesh.size, dtype=jnp.float32).reshape(-1, 3)
    program, _ = trace(project, x, default=False, tapes=[Multiply])
    assert "mul" in operations(program)
    assert "square" not in operations(program)
    taped = slap(project, default=False, tapes=[Multiply])
    actual = jax.jit(jax.value_and_grad(lambda x: taped(x).sum()))(x)
    expected = jax.jit(jax.value_and_grad(lambda x: project(x).sum()))(x)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)


def test_hole_can_protect_one_use_of_a_shared_call():
    """Only the unprotected use receives the replacement."""
    @jax.jit
    def compute(x):
        return jnp.square(x)

    def shared(x):
        y = compute(x)
        return hole(y), y

    program, _ = trace(shared, 3., default=False, tapes=[Multiply])
    ops = list(operations(program))
    assert ops.count("square") == ops.count("mul") == 1
    assert jax.jit(slap(shared, default=False, tapes=[Multiply]))(3.) == (9., 9.)


def test_custom_derivative_stays_opaque():
    """Keep a user-defined gradient even when its forward body would match."""
    custom = jax.custom_vjp(jnp.square)
    custom.defvjp(lambda x: (x * x, None), lambda _, g: (7 * g,))
    program = jax.make_jaxpr(jax.jit(custom))(2.)
    assert Visitor(Multiply).visit(program) is program
    assert jax.jit(jax.grad(slap(custom, default=False, tapes=[Multiply])))(2.) == 7.


def test_rule_cannot_rewrite_its_own_nested_output():
    """A replacement may itself call a compiled version of the original."""
    class CompileSquare(FlexTape):
        match = staticmethod(jnp.square)
        run = staticmethod(jax.jit(jnp.square))

    program, _ = trace(jax.checkpoint(jnp.square), 2., default=False, tapes=[CompileSquare])
    assert list(operations(program)) == ["remat2", "jit", "square"]


def test_later_rule_sees_replacements_inside_scan():
    """Apply NICE order inside a loop even when the caller lists rules in reverse."""
    class Power(FlexTape):
        NICE = 1
        match = staticmethod(lambda x: x * x)
        run = staticmethod(jnp.square)

    def compute(x):
        return jax.lax.map(jnp.square, x)

    x = jnp.arange(4, dtype=jnp.float32)
    program, _ = trace(compute, x, default=False, tapes=[Power, Multiply])
    assert list(operations(program)) == ["scan", "square"]


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_slot_inside_shard_map_and_scan(dtype):
    """Capture the local activation while matching the gather outside the map."""
    mesh = jax.make_mesh((jax.device_count(),), ("data",), axis_types=(jax.sharding.AxisType.Auto,))
    indices = jnp.arange(2 * mesh.size, dtype=jnp.int32) // 2

    def project(x, ids, activation, reverse=False):
        @jax.shard_map(mesh=mesh, in_specs=P("data"), out_specs=P("data"), check_vma=False)
        def local(rows):
            def step(carry, row):
                return carry, jax.vmap(activation)(jnp.sin(row))

            return jax.lax.scan(step, None, rows, reverse=reverse)[1]

        return local(x[ids])

    x = jnp.arange(6 * mesh.size, dtype=dtype).reshape(-1, 3)

    class Project(FlexTape):
        @classmethod
        def match_inputs(cls, producers):
            yield jax.typeof(x), jax.typeof(indices)

        @staticmethod
        def match(x, ids):
            return project(x, ids, slot[0])

        @staticmethod
        def run(x, ids):
            return jax.lax.optimization_barrier(project(x, ids, slots[0]))

    def compute(x, ids):
        return project(x, ids, lambda y: jnp.tanh(y.astype(jnp.float32)))

    program, _ = trace(compute, x, indices, default=False, tapes=[Project])
    assert "optimization_barrier" in operations(program)
    taped = slap(compute, default=False, tapes=[Project])
    expected = jax.jit(jax.value_and_grad(lambda a, i: compute(a, i).sum()))(x, indices)
    actual = jax.jit(jax.value_and_grad(lambda a, i: taped(a, i).sum()))(x, indices)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)

    reversed_scan = jax.make_jaxpr(lambda x, i: project(x, i, jnp.tanh, reverse=True))(x, indices)
    assert Visitor(Project).visit(reversed_scan) is reversed_scan


@pytest.mark.parametrize("repeat", [False, True])
def test_branch_slots(repeat):
    """A shared slot must agree across branches, even under JIT and checkpoint."""
    def choose(x, positive, negative):
        @jax.jit
        def compute(y):
            return jax.lax.cond(y > 0, jax.checkpoint(positive), negative, y)

        return compute(x)

    class Choose(FlexTape):
        @staticmethod
        def match(x):
            return choose(x, slot[0], slot[0 if repeat else 1])

        @staticmethod
        def run(x):
            result = choose(x, slots[0], slots[0 if repeat else 1])
            return jax.lax.optimization_barrier(result)

    for negative in (jnp.tanh, jnp.exp):
        def fn(x):
            return choose(x, jnp.tanh, negative)

        program, _ = trace(fn, 1., default=False, tapes=[Choose])
        assert ("optimization_barrier" in operations(program)) == (not repeat or negative is jnp.tanh)
        taped = jax.jit(slap(fn, default=False, tapes=[Choose]))
        for value in (-1., 1.):
            np.testing.assert_array_equal(taped(value), fn(value))


def test_slots_in_while_condition_and_update():
    """The loop test and update both capture functions of the current value."""
    def loop(x, test, update):
        return jax.lax.while_loop(lambda y: test(y) < 10, update, x)

    class Loop(FlexTape):
        @staticmethod
        def match(x):
            return loop(x, slot[0], slot[1])

        @staticmethod
        def run(x):
            return jax.lax.optimization_barrier(loop(x, slots[0], slots[1]))

    def compute(x):
        return loop(x, jnp.square, lambda y: y + 1)

    program, _ = trace(compute, 1., default=False, tapes=[Loop])
    assert "optimization_barrier" in operations(program)
    assert jax.jit(slap(compute, default=False, tapes=[Loop]))(1.) == 4.
