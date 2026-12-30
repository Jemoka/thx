"""Capture a computation for a FlexTape to replay."""

from collections.abc import Callable, Iterator, Mapping, Set
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from itertools import permutations, product
from typing import Any

import jax
from jax.extend import core
from jax.interpreters import batching
import numpy as np

from .base import FlexTape


# Only descend into ordinary JAX computations. A custom derivative,
# batching rule or reduction has its own contract for its body.
WHICH_BODIES_TO_VISIT_FROM_JAXPR = {
    "jit": ("jaxpr",),
    "remat2": ("jaxpr",),
    "scan": ("jaxpr",),
    "shard_map": ("jaxpr",),
    "cond": ("branches",),
    "while": ("cond_jaxpr", "body_jaxpr"),
}


@dataclass(frozen=True, eq=False)
class Capture:
    """A function matched by a slot. An empty sequence returns the input unchanged."""

    inputs: tuple[core.Var, ...]
    operations: tuple[core.JaxprEqn, ...]
    # Only an unrestricted slot can read other arrays or return one result
    # of a multi-output operation. Bind those arrays when tracing run().
    closure_output: core.Var | None = None
    dependencies: tuple[core.Var, ...] = ()
    bound_values: tuple[jax.Array, ...] = ()

    def __bool__(self) -> bool:
        """Tell whether the model applied any operations inside this slot.

        Returns:
            False for an identity function. You can still call it.
        """
        return bool(self.operations)

    def __call__(self, *arrays: jax.Array) -> jax.Array:
        """Apply the captured operations to a new group of inputs.

        Args:
            *arrays: One array per slot argument, in the order used in ``match``.

        Returns:
            The result of the calculation. An empty slot returns its input.

        Raises:
            TypeError: A closure argument isn't an array.
            ValueError: The argument count changed or a closure received a
                different logical shape or dtype.
        """
        values = dict(zip(self.inputs, arrays, strict=True))
        if self.closure_output is not None:
            for v, x in values.items():
                expected = v.aval
                if not isinstance(expected, jax.core.ShapedArray):
                    raise TypeError("A slot expects array arguments")
                if expected.shape != x.shape or expected.dtype != x.dtype:
                    raise ValueError(
                        f"Replay this slot with shape {expected.shape} and dtype "
                        f"{expected.dtype}, got {x.shape} and {x.dtype}"
                    )
            values.update(zip(self.dependencies, self.bound_values, strict=True))
        for step in self.operations:
            args = []
            for operand in step.invars:
                if isinstance(operand, core.Literal):
                    # A scalar in an elementwise slot can move between meshes.
                    # Drop its old sharding without strengthening weak types.
                    value = operand.val
                    if self.closure_output is None and not getattr(
                        operand.aval, "weak_type", False
                    ):
                        value = np.asarray(value)
                    args.append(value)
                else:
                    args.append(values[operand])
            primitive: Any = step.primitive
            outputs = primitive.bind(*args, **primitive.get_bind_params(step.params))
            values.update(
                zip(
                    step.outvars,
                    outputs if primitive.multiple_results else (outputs,),
                    strict=True,
                )
            )
        if self.closure_output is not None:
            return values[self.closure_output]
        return values[self.operations[-1].outvars[0]] if self.operations else arrays[0]

    def same_as(self, other: "Capture") -> bool:
        """Check whether two uses of the same slot agree.

        Args:
            other: A function found at another use of this slot number.

        Returns:
            True if both use the same operations, constants and argument order.
        """
        if len(self.inputs) != len(other.inputs) or len(self.operations) != len(
            other.operations
        ):
            return False
        if self.dependencies != other.dependencies:
            return False
        names = dict(zip(self.inputs, other.inputs, strict=True))
        names.update((v, v) for v in self.dependencies)
        for a, b in zip(self.operations, other.operations, strict=True):
            if not FlexTape.equivalent(a, b) or not FlexTape.same_inputs(
                names, a.invars, b.invars
            ):
                return False
            names.update(zip(a.outvars, b.outvars, strict=True))
        if self.closure_output is None:
            return other.closure_output is None
        return names[self.closure_output] is other.closure_output

    @classmethod
    def find(
        cls,
        result: core.Var,
        arguments: list[Any],
        producers: Mapping[core.Var, core.JaxprEqn],
        claimed: Set[core.Var],
    ) -> Iterator["Capture"]:
        """Walk backward until the remaining inputs fit the slot's arguments.

        For ``tanh(a + b)``, first try the whole result, then the sum,
        then the pair ``(a, b)``. Only the last option fits a two-input slot.

        Args:
            result: The value that the slot must produce.
            arguments: The inputs written inside ``slot[0](...)`` in the rule.
            producers: Maps each visible value to the operation that computed it.
            claimed: Values already replaced by an earlier match.

        Yields:
            Each calculation whose inputs fit the rule. The visitor checks
            how the model produced those inputs before accepting a match.
        """
        pending: list[tuple[tuple[core.Var, ...], tuple[core.JaxprEqn, ...]]] = [
            ((result,), ())
        ]
        seen: set[tuple[core.Var, ...]] = set()
        positions: dict[core.Var, int] = {}
        while pending:
            inputs, operations = pending.pop()
            if inputs in seen or not claimed.isdisjoint(inputs):
                continue
            seen.add(inputs)
            if len(inputs) == len(arguments):
                for order in permutations(inputs):
                    if all(
                        x.aval == y.aval for x, y in zip(arguments, order, strict=True)
                    ):
                        yield cls(order, operations)

            # A unary slot can use its input twice, as in x * tanh(x).
            # Follow the latest operation first until the branches meet.
            latest = None
            if len(arguments) == 1 and len(inputs) > 1:
                if not positions:
                    positions = {v: i for i, v in enumerate(producers)}
                latest = max(inputs, key=lambda v: positions.get(v, -1))
            for i, value in enumerate(inputs):
                if latest is not None and value is not latest:
                    continue
                eq = producers.get(value)
                if eq is None or not cls._elementwise(eq):
                    continue
                operands = tuple(v for v in eq.invars if isinstance(v, core.Var))
                # A shared input must be read before any operation that uses it.
                if any(step.outvars[0] in operands for step in operations):
                    continue
                remaining = tuple(
                    dict.fromkeys(inputs[:i] + operands + inputs[i + 1 :])
                )
                if len(arguments) == 1 or len(remaining) <= len(arguments):
                    pending.append((remaining, (eq, *operations)))

    @classmethod
    def find_closures(
        cls,
        result: core.Var,
        arguments: list[Any],
        producers: Mapping[core.Var, core.JaxprEqn],
        claimed: Set[core.Var],
    ) -> Iterator["Capture"]:
        """Find computations that read the slot arguments and other live arrays.

        For ``slot[0](h)`` matching ``gelu(h) @ w``, replay GELU and the
        projection. Read the original weight when the replacement runs.

        Args:
            result: The array the slot must return.
            arguments: The slot inputs in the rule.
            producers: Operations in program order, indexed by their results.
            claimed: Values already replaced by an earlier match.

        Yields:
            Each possible choice of inputs with its operations and dependencies.
        """
        # Walk back from the result. A slot can start at any matching
        # array on the way. The visitor checks what produced that array.
        ancestors = {result: None}
        steps: dict[core.JaxprEqn, None] = {}
        for value in reversed(tuple(producers)):
            if value not in ancestors or value in claimed:
                continue
            eq = producers[value]
            if eq.effects or eq in steps:
                continue
            steps[eq] = None
            for v in eq.invars:
                if isinstance(v, core.Var):
                    ancestors[v] = None

        candidates = [
            [v for v in ancestors if v.aval == arg.aval and v not in claimed]
            for arg in arguments
        ]
        for inputs in product(*candidates):
            if len(set(inputs)) != len(inputs):
                continue
            # Follow the inputs forward. Leave independent work, such as
            # preparing weights, in place so the closure can reuse it.
            produced = set(inputs)
            dependencies: dict[core.Var, None] = {}
            operations = []
            for step in reversed(steps):
                if any(v in inputs for v in step.outvars):
                    continue
                operands = [v for v in step.invars if isinstance(v, core.Var)]
                if produced.isdisjoint(operands):
                    continue
                for v in operands:
                    if v not in produced:
                        dependencies[v] = None
                produced.update(step.outvars)
                operations.append(step)
            if (
                result in produced
                and claimed.isdisjoint(produced)
                and claimed.isdisjoint(dependencies)
            ):
                yield cls(inputs, tuple(operations), result, tuple(dependencies))

    @staticmethod
    def _elementwise(eq: core.JaxprEqn) -> bool:
        """Allow only operations that can run independently on each element."""
        if (
            eq.params.get("sharding") is not None
            or eq.params.get("out_sharding") is not None
        ):
            return False
        if any(
            isinstance(v, core.Literal) and jax.numpy.shape(v.val) for v in eq.invars
        ):
            return False
        return eq.primitive in (
            jax.lax.convert_element_type_p,
            jax.lax.tanh_p,
            jax.lax.neg_p,
            jax.lax.exp_p,
            jax.lax.logistic_p,
            jax.lax.square_p,
            jax.lax.integer_pow_p,
            jax.lax.mul_p,
            jax.lax.div_p,
            jax.lax.add_p,
            jax.lax.sub_p,
            jax.lax.max_p,
            jax.lax.min_p,
        )


class Slot:
    """Write ``slot[0](x)`` in ``match`` to capture a function of x.

    In ``run``, call ``slots[0](x)`` to repeat the calculation.
    Use the same number twice to require the same function in both places,
    even across branches. For example, ``jax.lax.cond(pred, slot[0], slot[1], x)``
    captures a separate function for each branch.

    By default, each output depends only on the corresponding input elements.
    If ``run`` preserves the logical shape and order of every input, use
    ``slot[0](h, unsafe_allow_arbitrary_closures_im_preserving_logical_shape_i_swear=True)``
    to capture other pure computations, including projections with trainable
    weights. FlexTape checks shapes and dtypes. The rule must preserve order.

    A closure reads arrays available where the rule runs. If the rule wraps
    a shard map, pass shard-local arrays as additional slot arguments in
    both the pattern and the replacement, for example ``slots[0](h, w, counts)``.
    """

    marker: Any = core.Primitive("flextape_slot")
    marker.def_abstract_eval(
        lambda x, *others, number, dtype, allow_closure: x
        if dtype is None
        else x.update(dtype=dtype)
    )
    # A vmap inside the rule batches the placeholder before matching starts.
    batching.defvectorized(marker)  # type: ignore[no-untyped-call]
    _dtypes: ContextVar[dict[int, Any]] = ContextVar("slot_dtypes", default={})

    def __getitem__(self, number: int) -> Callable[..., jax.Array]:
        """Mark where FlexTape should look for a function.

        Args:
            number: The position of the function among the captures, starting at 0.

        Returns:
            A placeholder to call on one or more arrays inside ``match``.

        Raises:
            IndexError: The slot number is negative or not an integer.
        """
        if type(number) is not int or number < 0:
            raise IndexError("Slot numbers start at 0")
        return partial(self._mark, number=number, dtype=self._dtypes.get().get(number))

    def _mark(
        self,
        *arrays: jax.Array,
        number: int,
        dtype: Any,
        unsafe_allow_arbitrary_closures_im_preserving_logical_shape_i_swear: bool = False,
    ) -> jax.Array:
        result: jax.Array = self.marker.bind(
            *arrays,
            number=number,
            dtype=dtype,
            allow_closure=unsafe_allow_arbitrary_closures_im_preserving_logical_shape_i_swear,
        )
        return result

    @classmethod
    def equations(cls, graph: core.Jaxpr | core.ClosedJaxpr) -> Iterator[core.JaxprEqn]:
        """Find operations that can introduce a slot or change its dtype.

        Args:
            graph: A rule or the computation it might replace.

        Yields:
            Each operation, including those inside loops, branches and calls.
        """
        for eq in graph.eqns:
            yield eq
            for key in WHICH_BODIES_TO_VISIT_FROM_JAXPR.get(eq.primitive.name, ()):
                for body in jax.tree.leaves(eq.params[key]):
                    yield from cls.equations(body)

    def patterns(
        self,
        match: Callable[..., Any],
        inputs: tuple[Any, ...],
        casts: Mapping[tuple[int, ...], set[Any]],
    ) -> Iterator[tuple[core.ClosedJaxpr, Any]]:
        """Show the visitor how JAX records the rule with and without casts.

        For example, a projection can return bfloat16 scores. A model may
        convert them to float32 before applying a softcap. The loss then
        receives float32 and skips its own cast. Trace both versions so
        the visitor can recognize either sequence of operations.

        Args:
            match: The rule's example calculation.
            inputs: The shapes and dtypes to give its arguments.
            casts: Groups the model's cast destinations by array shape.

        Yields:
            The Jaxpr and output shapes for each version of the rule.

        Raises:
            ValueError: Slot numbers have gaps or do not start at zero.
        """
        try:
            original, shape = jax.make_jaxpr(match, return_shape=True)(*inputs)
        except (TypeError, ValueError):
            # Some combinations of input shapes cannot broadcast together.
            return
        yield original, shape
        options: dict[int, list[Any]] = {}
        for eq in self.equations(original):
            if eq.primitive is self.marker:
                value: Any = eq.invars[0].aval
                options[eq.params["number"]] = [
                    value.dtype,
                    *sorted(casts.get(value.shape, set()) - {value.dtype}, key=str),
                ]
        if not options:
            return
        if sorted(options) != list(range(len(options))):
            raise ValueError("Use consecutive slot numbers starting at 0")
        # A cast can change the operations JAX records after the slot. A fresh
        # callable keeps JAX from reusing the trace for the original dtype.
        variants = product(*options.values())
        next(variants)
        for types in variants:
            token = self._dtypes.set(dict(zip(options, types, strict=True)))
            try:
                variant = jax.make_jaxpr(partial(match), return_shape=True)(*inputs)
            except (TypeError, ValueError):
                continue
            finally:
                self._dtypes.reset(token)
            yield variant


class Slots:
    """Read the functions captured for the current call to ``run``."""

    _current: ContextVar[tuple[Capture, ...]] = ContextVar("captures", default=())

    def __getitem__(self, number: int) -> Capture:
        """Look up the function that matched ``slot[number]``.

        Args:
            number: The zero-based index used in ``match``.

        Returns:
            A callable. If the input passed through unchanged, the callable
            tests false and returns its input.

        Raises:
            IndexError: The current rule did not declare this slot.
        """
        functions = self._current.get()
        if type(number) is not int or not 0 <= number < len(functions):
            raise IndexError(f"No slot {number} in the current replacement")
        return functions[number]

    @contextmanager
    def bind(self, functions: tuple[Capture, ...]) -> Iterator[None]:
        """Make this match's functions available while the visitor calls ``run``.

        Args:
            functions: The captured functions in slot number order.

        Yields:
            Control to the visitor. Leaving the block restores any outer match.
        """
        token = self._current.set(functions)
        try:
            yield
        finally:
            self._current.reset(token)


slot = Slot()
slots = Slots()
