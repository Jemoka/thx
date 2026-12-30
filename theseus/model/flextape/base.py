"""Define how FlexTape recognizes an operation and replaces an expression."""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from inspect import signature
from itertools import product
from typing import Any, ClassVar

import numpy as np
from jax.extend import core


class FlexTape(ABC):
    """Describe an expression and an alternative way to compute it."""

    NICE: ClassVar[int] = 0  # Higher values run later.

    @staticmethod
    @abstractmethod
    def match(*args: Any, **kwargs: Any) -> Any:
        """Describe the expression you want FlexTape to replace.

        Args:
            *args: The arrays that feed the expression.
            **kwargs: Named arguments to the expression.

        Returns:
            An array or a tree of arrays that the rule will replace together.
        """

    @staticmethod
    @abstractmethod
    def run(*args: Any, **kwargs: Any) -> Any:
        """Compute the same result as ``match`` using your preferred implementation.

        Args:
            *args: The arrays that fed the original expression.
            **kwargs: Named arguments to the replacement.

        Returns:
            The same output structure, values, shapes and dtypes as ``match``.
        """

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Given the operations in a function, return inputs to try with ``match``.

        FlexTape gives you a mapping from each JAX variable (``core.Var``)
        to the operation that produced it (``core.JaxprEqn``).

        Yield one tuple per call you want FlexTape to try. For example,
        for ``match(x, y)``, write ``yield x.aval, y.aval``. Each array's
        ``.aval`` is a ``jax.core.ShapedArray`` describing its shape and dtype.
        FlexTape uses these descriptions to trace ``match`` without array data.

        Yield a variable itself to require that exact input. For example,
        after verifying that a sort produced a permutation, yield the sort's
        output variable. A different array of the same shape might contain
        repeats. Both ``match`` and ``run`` receive the array. You can also
        pass None for an absent optional argument.

        The default tries every combination of input shapes and dtypes.
        Override this method to skip combinations you know cannot match.

        Args:
            producers: Maps each result to its operation. Read the operation's
                inputs from ``producers[result].invars``.

        Returns:
            An iterable of tuples, with one abstract value per argument
            in the order ``match`` expects. For ``match(x)``, use ``(x.aval,)``.
        """
        types = dict.fromkeys(
            v.aval
            for eq in producers.values()
            for v in eq.invars
            if isinstance(v, core.Var)
        )
        return product(types, repeat=len(signature(cls.match).parameters))

    @classmethod
    def equivalent(cls, pattern: core.JaxprEqn, candidate: core.JaxprEqn) -> bool:
        """Decide whether one operation matches the one in your rule.

        By default, both operations must have the same shapes, dtypes and
        parameters. If they call other functions, compare the operations
        inside those functions too.

        This check ignores custom derivatives. Override it if your rule
        depends on a particular derivative. Keep the default checks by
        calling ``super().equivalent(pattern, candidate)``.

        Args:
            pattern: An operation JAX recorded while tracing ``match``.
            candidate: The operation being checked in the user's function.

        Returns:
            True if the visitor should continue comparing the inputs.
        """
        if (
            pattern.primitive is not candidate.primitive
            or pattern.effects
            or candidate.effects
        ):
            return False
        for left, right in (
            (pattern.invars, candidate.invars),
            (pattern.outvars, candidate.outvars),
        ):
            if [v.aval for v in left] != [v.aval for v in right]:
                return False
        ignored = {
            core.primitives.custom_jvp_call_p: {"jvp_jaxpr_fun", "symbolic_zeros"},
            core.primitives.custom_vjp_call_p: {
                "fwd_jaxpr_thunk",
                "bwd",
                "out_trees",
                "symbolic_zeros",
            },
        }.get(pattern.primitive, set())
        return cls.equal(
            {k: v for k, v in pattern.params.items() if k not in ignored},
            {k: v for k, v in candidate.params.items() if k not in ignored},
        )

    @classmethod
    def equal(cls, a: Any, b: Any) -> bool:
        """Compare the settings JAX records for two operations.

        A setting can be as simple as the axis of a sum or as large as
        the function that runs inside a loop. For a function, compare
        each operation and check that it reads the corresponding inputs.

        Args:
            a: A parameter value from the pattern traced by ``match``.
            b: The corresponding value from the model.

        Returns:
            True if both values agree under this rule's comparison.
        """
        if type(a) is not type(b):
            return False
        if isinstance(a, core.ClosedJaxpr):
            return cls.equal(a.consts, b.consts) and cls.equal(a.jaxpr, b.jaxpr)
        if isinstance(a, core.Jaxpr):
            if len(a.eqns) != len(b.eqns) or a.effects or b.effects:
                return False
            names: dict[core.Var, core.Var] = {}
            for left, right in ((a.constvars, b.constvars), (a.invars, b.invars)):
                if [v.aval for v in left] != [v.aval for v in right]:
                    return False
                names.update(zip(left, right, strict=True))
            for x, y in zip(a.eqns, b.eqns, strict=True):
                if not cls.equivalent(x, y) or not cls.same_inputs(
                    names, x.invars, y.invars
                ):
                    return False
                names.update(zip(x.outvars, y.outvars, strict=True))
            return cls.same_inputs(names, a.outvars, b.outvars)
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(cls.equal(a[k], b[k]) for k in a)
        if isinstance(a, (tuple, list)):
            return len(a) == len(b) and all(
                cls.equal(x, y) for x, y in zip(a, b, strict=True)
            )
        if a is b:
            return True
        if isinstance(a, (np.ndarray, np.generic, float)):
            return (
                np.asarray(a).dtype == np.asarray(b).dtype
                and np.shape(a) == np.shape(b)
                and np.asarray(a).tobytes() == np.asarray(b).tobytes()
            )
        if hasattr(a, "aval"):
            return False
        return bool(a == b)

    @staticmethod
    def same_inputs(names: dict[Any, Any], left: Any, right: Any) -> bool:
        """Check that two operations read the same inputs in the same order.

        Separate traces give variables different names. If a pattern's
        ``x`` corresponds to the model's ``y``, then ``x - 1`` matches
        ``y - 1`` but fails to match ``1 - y``.

        Args:
            names: Maps variables from the first trace to the second.
            left: Variables and literals read in the first trace.
            right: Variables and literals read in the second trace.

        Returns:
            True if each variable has its expected counterpart and each
            literal has the same JAX type and exact bits.
        """
        if len(left) != len(right):
            return False
        for x, y in zip(left, right, strict=True):
            if isinstance(x, core.Literal):
                # Separate traces can give the same scalar distinct JAX wrappers.
                # Compare literals inside a call just as we do at the top level.
                if (
                    not isinstance(y, core.Literal)
                    or x.aval != y.aval
                    or np.asarray(x.val).tobytes() != np.asarray(y.val).tobytes()
                ):
                    return False
            elif names.get(x) is not y:
                return False
        return True
