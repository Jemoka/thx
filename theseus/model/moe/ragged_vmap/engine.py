"""Batch each operation over tokens, groups, or neither.

An operation using a shared parameter can produce one gradient per token.
Discard gradients from unused rows before adding them together. Here the
buffer holds one token and one unused row. The derivative of sqrt(0) in
the second row must not change the derivative of sqrt(4 * scale).

    run = ragged_vmap(
        lambda x, scale: jnp.sqrt(x * scale),
        jnp.array([1]),
        in_axes=(Split(0), None),
    )
    x = jnp.array([4., 0.])
    run(x, 1.)  # [2., 0.]
    jax.grad(lambda scale: run(x, scale).sum())(1.)  # 1.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, ClassVar, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend import core, linear_util
from jax.interpreters import ad, batching, mlir, partial_eval

from .protos import Group, Split


class Value(NamedTuple):
    """An array with a leading token or group axis. None means shared."""

    array: jax.Array
    axis: Split | Group | None

    @staticmethod
    def common_axis(values: Sequence[Value]) -> Split | Group | None:
        """Find the smallest layout that can hold every operand.

        Args:
            values: Inputs to an operation or alternatives at a branch.

        Returns:
            Split if any value varies by token, otherwise Group if any
            varies by group, otherwise None.
        """
        if any(isinstance(v.axis, Split) for v in values):
            return Split(0)
        if any(isinstance(v.axis, Group) for v in values):
            return Group(0)
        return None

    def align(self, axis: Split | Group | None, engine: Interpreter) -> Value:
        """Repeat this value for the groups or tokens that use it.

        Args:
            axis: The layout required by the consuming operation.
            engine: The assignment of tokens to groups.

        Returns:
            A value with the requested leading axis.

        Raises:
            ValueError: The requested layout would discard a mapped axis.
        """
        if self.axis == axis:
            return Value(self.array, axis)
        if axis is None or isinstance(self.axis, Split):
            raise ValueError("A packed value cannot lose its mapped axis")

        # The transpose adds a gradient for each copy of a shared value.
        # In BF16, 256 + 1 already rounds back to 256. Widen before making
        # copies so the backward pass rounds only after adding them.
        x = jnp.asarray(self.array)
        dtype = x.dtype
        if dtype in (jnp.bfloat16, jnp.float16):
            x = x.astype(jnp.float32)
        if self.axis is None:
            size = engine.capacity if isinstance(axis, Split) else engine.sizes.size
            x = jnp.broadcast_to(x, (size, *x.shape))
        else:
            x = x[engine.group_ids]
        return Value(x.astype(dtype) if x.dtype != dtype else x, axis)

    def select(self, active: jax.Array, other: jax.Array) -> Value:
        """Keep active entries and take the rest from another array.

        Args:
            active: A boolean per token or group, or one shared boolean.
            other: Replacement values with the same shape as this array.

        Returns:
            The selected array with its original axis.
        """
        mask = jax.lax.broadcast_in_dim(
            active, jnp.shape(self.array), tuple(range(active.ndim))
        )
        return Value(jax.lax.select(mask, self.array, other), self.axis)


# Checkpoint the array while keeping its axis static.
jax.tree_util.register_pytree_node(
    Value, lambda v: ((v.array,), v.axis), lambda axis, xs: Value(xs[0], axis)
)


class Projection(Value):
    """A ragged dot already returns zero on every unused row."""


jax.tree_util.register_pytree_node(
    Projection, lambda v: ((v.array,), v.axis), lambda axis, xs: Projection(xs[0], axis)
)


#### visitor ####


class Visitor(ABC):
    """Handle operations that need to know which tokens belong to each group."""

    PRIMITIVES: ClassVar[tuple[str, ...]]

    @staticmethod
    @abstractmethod
    def visit(
        equation: core.JaxprEqn, inputs: tuple[Value, ...], engine: Interpreter
    ) -> tuple[Value, ...]:
        """Apply one operation to the packed inputs.

        Args:
            equation: The operation JAX recorded for one token.
            inputs: Its operands in argument order.
            engine: The group sizes and interpreter for nested calls.

        Returns:
            One value per result, with any mapped axis in front.
        """


#### interpreter ####


# A cast or other transformation of a group parameter runs only once
# across examples. Keep the mask unbatched too if every operand is shared.
_used: Any = core.Primitive("ragged_used")
_used.def_impl(lambda mask, *args: mask)
_used.def_abstract_eval(lambda mask, *args: mask)
ad.primitive_jvps[_used] = lambda args, tangents: (_used.bind(*args), tangents[0])
mlir.register_lowering(_used, lambda ctx, mask, *args: [mask])


@dataclass(frozen=True)
class Interpreter:
    """Use ordinary vmap for operations on tokens or group parameters.

    Attributes:
        sizes: Number of tokens in each group.
        capacity: Length of the packed axis, including any unused tail.
        axis_name: Name used to look up token positions within a group.
        visitors: Operation names and the visitors that handle them.
        batch_ndim: Number of outer example axes hidden by vmap.
        conditions: Which tokens or groups entered each enclosing branch.
        observed: Result indices that contribute to group or shared outputs.
        positions: Token index within each sender's original group, if rows
            from multiple senders now share a group.
    """

    sizes: jax.Array
    capacity: int
    axis_name: Hashable | None
    visitors: Mapping[str, type[Visitor]]
    batch_ndim: int = 0
    conditions: tuple[Value, ...] = ()
    observed: tuple[int, ...] = ()
    positions: jax.Array | None = None

    @property
    def group_ids(self) -> jax.Array:
        """Return each token's group. Trailing rows get an out-of-range ID."""
        return jnp.searchsorted(
            jnp.cumsum(self.sizes), jnp.arange(self.capacity), side="right"
        )

    def tokens(self, value: Value) -> jax.Array:
        """Expand a group or shared value to one entry per token.

        Args:
            value: A token, group or shared array.

        Returns:
            An array with the token axis in front.
        """
        return value.align(Split(0), self).array

    def output(self, value: Value) -> jax.Array:
        """Return packed token rows with zero padding after the last group.

        Args:
            value: A result of the token computation.

        Returns:
            One row per token, followed by zeros up to the buffer capacity.
        """
        x = self.tokens(value)
        if isinstance(value, Projection):
            return x
        return Value(x, Split(0)).select(self.active_rows, jnp.zeros_like(x)).array

    #### active tokens and groups ####

    @property
    def active_rows(self) -> jax.Array:
        """Return True for each token that entered the current branch."""
        rows = jnp.arange(self.capacity) < self.sizes.sum()
        for condition in self.conditions:
            rows = rows & self.tokens(condition)
        return rows

    def active(
        self, axis: Split | Group | None, inputs: tuple[Value, ...]
    ) -> jax.Array | None:
        """Find the calls that contribute to this operation's result.

        Args:
            axis: One result per token, per group, or shared by all.
            inputs: Operands of the operation, possibly shared across examples.

        Returns:
            True where the result is used, or None if all entries are used.
        """
        if isinstance(axis, Split):
            return self.active_rows
        if self.observed and not self.conditions:
            return None
        if any(isinstance(c.axis, Split) for c in self.conditions):
            active = jnp.zeros_like(self.sizes, dtype=jnp.bool_)
            active = active.at[self.group_ids].max(self.active_rows, mode="drop")
        else:
            active = (
                jnp.ones_like(self.sizes, dtype=jnp.bool_)
                if self.observed
                else self.sizes > 0
            )
            for condition in self.conditions:
                active = active & condition.array
        if axis is None:
            active = active.any()

        return cast(jax.Array, _used.bind(active, *(v.array for v in inputs)))

    @staticmethod
    def _batch_used(
        args: tuple[jax.Array, ...], dims: tuple[int | None, ...]
    ) -> tuple[jax.Array, int | None]:
        mask, *arrays = args
        axis = dims[0]
        if axis is not None and all(d is None for d in dims[1:]):
            mask = mask.any(axis=axis)
            axis = None
        return _used.bind(mask, *arrays), axis

    #### operations ####

    def _visit(self, eq: core.JaxprEqn, inputs: tuple[Value, ...]) -> tuple[Value, ...]:
        primitive: Any = eq.primitive
        if eq.effects:
            raise NotImplementedError(f"Cannot map effects in {primitive}")
        if primitive.name in self.visitors:
            return self.visitors[primitive.name].visit(eq, inputs, self)

        # A weight cast or layout change can pass straight through.
        # Ask JAX how the operation propagates a small change dx in x.
        # If the only two steps are f(x) and f(dx), the derivative never
        # reads x. Masking here would copy every weight for each sender.
        if (
            len(inputs) == len(eq.outvars) == 1
            and not isinstance(inputs[0].axis, Split)
            and primitive in ad.primitive_transposes
            and primitive in ad.primitive_jvps
            and isinstance(spec := eq.invars[0].aval, jax.core.ShapedArray)
            and isinstance(result := eq.outvars[0].aval, jax.core.ShapedArray)
            and spec.size == result.size
            and jnp.issubdtype(spec.dtype, jnp.inexact)
        ):
            rule = ad.primitive_jvps[primitive]
            try:
                graph = jax.make_jaxpr(lambda x, dx: rule((x,), (dx,), **eq.params))(
                    spec, spec
                ).jaxpr
            except (ValueError, NotImplementedError):
                # Some forward-only operations reject differentiation.
                graph = None
            if (
                graph is not None
                and len(graph.eqns) == len(graph.outvars) == 2
                and all(
                    step.primitive is primitive
                    and step.invars == [x]
                    and step.outvars == [y]
                    and step.params == eq.params
                    for step, x, y in zip(
                        graph.eqns, graph.invars, graph.outvars, strict=True
                    )
                )
            ):
                return self.batch(eq, inputs)

        # The backward pass adds the gradients of every copy of a shared
        # value. Mask each contribution before that sum, while we still
        # know which token it came from. A zero incoming gradient alone
        # does not help for sqrt(0) because zero times infinity is NaN.
        axis = Value.common_axis(inputs)
        guarded = list(inputs)
        active = None
        for i, (var, value) in enumerate(zip(eq.invars, inputs, strict=True)):
            if (
                isinstance(value.axis, Split)
                or isinstance(var, core.Literal)
                or not isinstance(var.aval, jax.core.ShapedArray)
                or not jnp.issubdtype(var.aval.dtype, jnp.inexact)
            ):
                continue
            if active is None:
                active = self.active(axis, inputs)
            value = value.align(axis, self)
            guarded[i] = (
                value
                if active is None
                else value.select(active, jax.lax.stop_gradient(value.array))
            )
        results = self.batch(eq, tuple(guarded))
        if isinstance(axis, Group) and active is not None:
            # A dense implementation of ragged dot can otherwise multiply
            # a zero by an empty expert's nonfinite weight, e.g. log(0).
            return tuple(v.select(active, jnp.zeros_like(v.array)) for v in results)
        return results

    @staticmethod
    def _parameters_on_mesh(
        eq: core.JaxprEqn, mesh: jax.sharding.AbstractMesh
    ) -> dict[str, Any]:
        """Replay an operation and its nested functions on the expert's mesh."""
        source = eq.ctx.cur_abstract_mesh
        if not mesh.manual_axes or source == mesh:
            return eq.params

        # JAX records the sender's mesh even inside a call like relu.
        # Its derivative creates zeros with that placement. Both programs
        # need to use the same mesh as the token now being processed.
        def stage(fn: Callable[..., Any], *args: Any) -> Any:
            # A pullback receives actual arrays on the owner. A delayed
            # trace receives only flags and still has the original input
            # types. Finish that trace before moving the resulting code.
            if any(isinstance(x, jax.Array) for x in args):
                return fn(*args)
            with jax.sharding.use_abstract_mesh(source):
                program = fn(*args)
            return jax.tree.map(place, program)

        def place(value: Any) -> Any:
            if isinstance(value, core.ClosedJaxpr):
                return core.ClosedJaxpr(place(value.jaxpr), value.consts)
            if isinstance(value, core.Jaxpr):
                equations = []
                for step in value.eqns:
                    # Leave a function that chose its own mesh alone.
                    if step.ctx.cur_abstract_mesh != source:
                        equations.append(step)
                        continue
                    # Keep the original random number settings.
                    with step.ctx.manager, jax.sharding.use_abstract_mesh(mesh):
                        context = type(step.ctx)()
                    nested = Interpreter._parameters_on_mesh(step, mesh)
                    equations.append(step.replace(ctx=context, params=nested))
                return value.replace(eqns=equations)  # type: ignore[no-untyped-call]
            if isinstance(value, linear_util.WrappedFun):
                return linear_util.transformation2(stage)(value)
            if (
                isinstance(value, jax.sharding.NamedSharding)
                and value.mesh.abstract_mesh == source
            ):
                return value.update(mesh=mesh)
            if isinstance(value, jax.sharding.AbstractMesh) and value == source:
                return mesh
            return value

        return cast(dict[str, Any], jax.tree.map(place, eq.params))

    def batch(self, eq: core.JaxprEqn, inputs: tuple[Value, ...]) -> tuple[Value, ...]:
        """Apply JAX's batching rule over the leading axis.

        Args:
            eq: Operation traced on one token.
            inputs: Operands in the order JAX recorded.

        Returns:
            Results mapped over tokens, groups, or neither.
        """
        primitive: Any = eq.primitive
        # Operations on parameters alone run once per group. Only gather a
        # group value when the same operation also consumes individual tokens.
        axis = Value.common_axis(inputs)
        axes = tuple(0 if v.axis else None for v in inputs)
        args = [
            self.tokens(v)
            if isinstance(axis, Split) and isinstance(v.axis, Group)
            else v.array
            for v in inputs
        ]

        mesh = jax.sharding.get_abstract_mesh()
        params = self._parameters_on_mesh(eq, mesh)

        def apply(*xs: jax.Array) -> Any:
            return primitive.bind(*xs, **primitive.get_bind_params(params))

        if axis is not None:
            # Inside a fully manual shard_map the leading axis is already local.
            # JAX otherwise inserts an invalid UNCONSTRAINED sharding here.
            spmd: tuple[str, ...] | None = None
            if (
                primitive.name == "sharding_constraint"
                and not mesh.empty
                and not mesh.auto_axes
            ):
                spmd = ()
            result = jax.vmap(apply, in_axes=axes, spmd_axis_name=spmd)(*args)
        else:
            result = apply(*args)
        arrays = result if primitive.multiple_results else (result,)
        return tuple(Value(x, axis) for x in arrays)

    #### programs ####

    def run(
        self,
        program: core.ClosedJaxpr,
        inputs: tuple[Value, ...],
        targets: Sequence[Split | Group | None] | None = None,
    ) -> tuple[Value, ...]:
        """Evaluate the recorded operations in order.

        Args:
            program: The function JAX traced for one token.
            inputs: Packed, indexed or shared values for its arguments.
            targets: Results to return per token, per group or once for
                everyone. By default only token results are observed.

        Returns:
            The flat results in the order recorded by JAX.
        """
        #### outer example axes ####

        if targets is not None:
            # Scan and checkpoint trace their bodies before JAX applies
            # the outer vmaps. Count the example axes at the map boundary
            # so a nested projection can install one rule for each axis.
            @jax.custom_batching.custom_vmap
            def examples(
                sizes: jax.Array, *arrays: jax.Array
            ) -> tuple[jax.Array, jax.Array]:
                return sizes, sizes

            @examples.def_vmap
            def reveal(
                size: int, mapped: list[bool], sizes: jax.Array, *arrays: jax.Array
            ) -> tuple[tuple[jax.Array, jax.Array], tuple[bool, bool]]:
                if not mapped[0]:
                    sizes = jnp.broadcast_to(sizes, (size, *sizes.shape))
                # The first copy follows vmap. The second exposes the
                # full shape so the projection can count example axes.
                return examples(sizes, *arrays), (True, False)

            # A caller may vmap only the rows or a captured parameter.
            # Keep the original counts visible to the projection matcher
            # when they already have every example axis.
            arrays = (*program.consts, *(v.array for v in inputs))
            counts, full = examples(self.sizes, *jax.lax.stop_gradient(arrays))
            _, original = examples(self.sizes)
            if original.ndim == full.ndim:
                counts = self.sizes
            self = replace(self, sizes=counts, batch_ndim=full.ndim - 1)

        #### bound variables and results ####

        # Replay the token on the mesh that owns its expert.
        mesh = jax.sharding.get_abstract_mesh()
        graph = program.jaxpr
        values = {
            v: Value(x, None)
            for v, x in zip(graph.constvars, program.consts, strict=True)
        }
        values.update(zip(graph.invars, inputs, strict=True))

        def read(v: Any) -> Value:
            if not isinstance(v, core.Literal):
                return values[v]
            # Even a scalar like -0.5 can retain the sender's mesh.
            # A NumPy view keeps JAX's weak type and shares the data
            # while letting JAX infer placement again on the owner.
            x = v.val
            if (
                isinstance(x, np.ndarray)
                and isinstance(v.aval, jax.core.ShapedArray)
                and v.aval.sharding.mesh != mesh
            ):
                x = x.view()
            return Value(x, None)

        # A requested group result also exists for an empty group. Trace
        # just those dependencies so the token calculation can ignore it.
        observed = (
            self.observed
            if targets is None
            else tuple(
                i for i, target in enumerate(targets) if not isinstance(target, Split)
            )
        )
        visible: set[core.Var] = set()
        if observed:
            # Ask JAX which operations survive if only those results are
            # requested. This also tracks a loop carry across iterations.
            needed = [i in observed for i in range(len(graph.outvars))]
            if targets is not None and not all(needed):
                # An expert may log the same scale it applies to tokens.
                # Keep a scale for every group, but only differentiate
                # the token calculation for groups that received a token.
                def evaluate(
                    keep: list[bool], engine: Interpreter
                ) -> tuple[Value, ...]:
                    body, used = partial_eval.dce_jaxpr(graph, keep)
                    args = tuple(
                        x for x, take in zip(inputs, used, strict=True) if take
                    )
                    return engine.run(core.ClosedJaxpr(body, program.consts), args)

                stats = replace(self, observed=tuple(range(len(observed))))
                extras = iter(evaluate(needed, stats))
                rows = iter(evaluate([not keep for keep in needed], self))
                return tuple(next(extras if keep else rows) for keep in needed)

            retained, _ = partial_eval.dce_jaxpr(graph, needed)
            visible.update(v for eq in retained.eqns for v in eq.outvars)

        #### evaluate the operations ####

        # A direct grouped dot already ignores the unused tail. Keep its
        # gather visible even if a residual reads the same input elsewhere.
        # Other consumers need a gradient barrier for e.g. sqrt(0) on padding.
        unprotected = {
            v
            for v, value in zip(graph.invars, inputs, strict=True)
            if isinstance(value.axis, Split)
        }
        protected: dict[core.Var, Value] = {}
        for eq in graph.eqns:
            operands = []
            for v in eq.invars:
                value = read(v)
                if (
                    isinstance(v, core.Var)
                    and v in unprotected
                    and eq.primitive.name not in ("dot_general", "jit", "closed_call")
                ):
                    if v not in protected:
                        x = value.array
                        protected[v] = value.select(
                            self.active_rows, jax.lax.stop_gradient(x)
                        )
                    value = protected[v]
                operands.append(value)
            with eq.ctx.manager, jax.sharding.use_abstract_mesh(mesh):
                keep = tuple(i for i, v in enumerate(eq.outvars) if v in visible)
                engine = self if keep == self.observed else replace(self, observed=keep)
                results = engine._visit(eq, tuple(operands))
            values.update(zip(eq.outvars, results, strict=True))
        return tuple(read(v) for v in graph.outvars)


batching.primitive_batchers[_used] = Interpreter._batch_used
