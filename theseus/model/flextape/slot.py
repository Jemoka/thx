"""Capture a function from a model so a FlexTape can call it on smaller arrays."""

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from itertools import permutations, product
from typing import Any

import jax
from jax.extend import core

from .base import FlexTape


@dataclass(frozen=True, eq=False)
class Capture:
    """A function matched by a slot. An empty sequence returns the input unchanged."""

    inputs: tuple[core.Var, ...]
    operations: tuple[core.JaxprEqn, ...]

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
            ValueError: The number of arrays differs from the slot's argument count.
        """
        values = dict(zip(self.inputs, arrays, strict=True))
        for step in self.operations:
            args = [
                v.val if isinstance(v, core.Literal) else values[v] for v in step.invars
            ]
            primitive: Any = step.primitive
            values[step.outvars[0]] = primitive.bind(*args, **step.params)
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
        names = dict(zip(self.inputs, other.inputs, strict=True))
        for a, b in zip(self.operations, other.operations, strict=True):
            if not FlexTape.equivalent(a, b) or not FlexTape._same_inputs(
                names, a.invars, b.invars
            ):
                return False
            names[a.outvars[0]] = b.outvars[0]
        return True

    @classmethod
    def find(
        cls,
        result: core.Var,
        arguments: list[Any],
        producers: Mapping[core.Var, core.JaxprEqn],
        claimed: set[core.Var],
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
        while pending:
            inputs, operations = pending.pop()
            if inputs in seen or claimed.intersection(inputs):
                continue
            seen.add(inputs)
            if len(inputs) == len(arguments):
                for order in permutations(inputs):
                    if all(
                        x.aval == y.aval for x, y in zip(arguments, order, strict=True)
                    ):
                        yield cls(order, operations)

            for i, value in enumerate(inputs):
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
                if len(remaining) <= len(arguments):
                    pending.append((remaining, (eq, *operations)))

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
    Use the same number twice to require the same function in both places.
    """

    marker: Any = core.Primitive("flextape_slot")
    marker.def_abstract_eval(
        lambda x, *others, number, dtype: x if dtype is None else x.update(dtype=dtype)
    )
    _dtypes: ContextVar[dict[int, Any]] = ContextVar("slot_dtypes", default={})

    def __getitem__(self, number: int) -> Callable[..., jax.Array]:
        """Mark where FlexTape should look for an elementwise function.

        Args:
            number: The position of the function among the captures, starting at 0.

        Returns:
            A placeholder to call on one or more arrays inside ``match``.

        Raises:
            IndexError: The slot number is negative or not an integer.
        """
        if type(number) is not int or number < 0:
            raise IndexError("Slot numbers start at 0")
        return partial(
            self.marker.bind, number=number, dtype=self._dtypes.get().get(number)
        )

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
        for eq in original.jaxpr.eqns:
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
