"""Find and replace expressions while JAX records a function."""

from collections import defaultdict
from typing import Any, NamedTuple

import jax
import numpy as np
from jax.extend import core

from .base import FlexTape
from .hole import _hole


class _Replacement(NamedTuple):
    """All outputs of one match share a single call to run."""

    inputs: tuple[core.Var, ...]
    outputs: tuple[core.Var, ...]
    tree: jax.tree_util.PyTreeDef


class Visitor:
    """Apply one FlexTape rule to a Jaxpr.

    A Jaxpr lists operations in the order they run. Each operation reads
    variables and writes its results to new variables. To find a squared
    ReLU, start at a square and look up which operation wrote its input.
    If that operation is ReLU, its input is the argument for the rule.

    Visit results in program order so the first of two overlapping matches
    wins. Record the replacements before rebuilding the function so a rule
    cannot match its own output.
    """

    def __init__(self, rule: type[FlexTape]) -> None:
        """Choose the rule to apply on each visit.

        Args:
            rule: The FlexTape that describes what to find and how to replace it.
        """
        self.rule = rule
        self._producers: dict[core.Var, core.JaxprEqn] = {}
        self._claimed: set[core.Var] = set()
        self._replacements: dict[core.Var, _Replacement] = {}
        self._positions: dict[core.Var, int] = {}

    def visit(self, program: core.ClosedJaxpr) -> core.ClosedJaxpr:
        """Replace every nonoverlapping match in the given function.

        For example, if the function returns two independent squared ReLUs,
        both become calls to the rule's ``run`` method. If it returns
        ``(hole(y), y)``, only the second use of ``y`` can change.

        Args:
            program: The operations and constants recorded by JAX.

        Returns:
            A Jaxpr with the replacements, or the original if nothing matched.

        Raises:
            TypeError: The replacement changed the output structure, shape or dtype.
        """
        self._claimed.clear()
        self._replacements.clear()
        graph = program.jaxpr
        visible, _ = self._dependencies(graph)
        self._producers = {
            v: eq
            for eq in graph.eqns
            if eq.primitive is not _hole
            and not eq.effects
            and visible.intersection(eq.outvars)
            for v in eq.outvars
        }
        if not self._producers:
            return program

        self._positions = {v: i for i, eq in enumerate(graph.eqns) for v in eq.outvars}
        # Trace once per input signature. Only try patterns that can produce
        # the shape and dtype of the value we are visiting.
        patterns = defaultdict(list)
        for inputs in dict.fromkeys(self.rule.input_signatures(self._producers)):
            pattern = self._trace_pattern(inputs)
            if pattern is not None:
                patterns[pattern[0].aval].append(pattern)

        for result in self._producers:
            for pattern in patterns.get(result.aval, ()):
                if self._visit_expression(result, *pattern):
                    break
        if not self._replacements:
            return program

        def rebuild(*inputs: Any) -> list[Any]:
            """Record the rewritten function using JAX's own tracing machinery."""
            values = dict(zip(graph.constvars, program.consts, strict=True))
            values.update(zip(graph.invars, inputs, strict=True))
            originals = values.copy()
            live, protected = self._dependencies(graph)
            for eq in graph.eqns:
                with eq.ctx.manager:
                    if protected.intersection(eq.outvars) or (
                        eq.primitive is _hole and live.intersection(eq.outvars)
                    ):
                        self._emit(eq, originals)
                        # Share the original calculation until a replacement
                        # changes an input. Never repeat a side effect.
                        unchanged = self._replacement_for(eq) is None and all(
                            isinstance(v, core.Literal) or values.get(v) is originals[v]
                            for v in eq.invars
                        )
                        if eq.primitive is _hole or eq.effects or unchanged:
                            values.update((v, originals[v]) for v in eq.outvars)
                            continue
                    if eq.effects or live.intersection(eq.outvars):
                        replacement = self._replacement_for(eq)
                        if replacement is None:
                            self._emit(eq, values)
                        elif replacement.outputs[0] not in values:
                            self._replace(replacement, values)
            return [
                v.val if isinstance(v, core.Literal) else values[v]
                for v in graph.outvars
            ]

        return jax.make_jaxpr(rebuild)(*program.in_avals)

    def _trace_pattern(
        self, inputs: tuple[Any, ...]
    ) -> tuple[core.Var, core.Jaxpr, jax.tree_util.PyTreeDef] | None:
        """Start at the last returned operation so its inputs can identify earlier outputs."""
        try:
            closed, shape = jax.make_jaxpr(self.rule.match, return_shape=True)(*inputs)
        except (TypeError, ValueError):
            # For example, two arrays might not broadcast together.
            return None
        graph = closed.jaxpr
        if graph.effects or graph.constvars or not graph.outvars:
            return None
        if any(isinstance(v, core.Literal) or v in graph.invars for v in graph.outvars):
            return None
        for eq in reversed(graph.eqns):
            for v in eq.outvars:
                if v in graph.outvars:
                    return v, graph, jax.tree.structure(shape)
        return None

    def _visit_expression(
        self,
        result: core.Var,
        root: core.Var,
        pattern: core.Jaxpr,
        tree: jax.tree_util.PyTreeDef,
    ) -> bool:
        """Match every output with the same inputs before changing any of them."""
        expected = {v: eq for eq in pattern.eqns for v in eq.outvars}

        def visit_input(
            want: Any, got: Any, bindings: dict[core.Var, core.Var]
        ) -> bool:
            """Follow each input back to its producer, respecting the output index."""
            if want.aval != got.aval:
                return False
            if isinstance(want, core.Literal) or isinstance(got, core.Literal):
                return (
                    isinstance(want, core.Literal)
                    and isinstance(got, core.Literal)
                    and np.asarray(want.val).tobytes() == np.asarray(got.val).tobytes()
                )
            if want in bindings:
                return bindings[want] is got
            if want in pattern.invars:
                bindings[want] = got
                return True
            eq = self._producers.get(got)
            if eq is None or got in self._claimed or got in bindings.values():
                return False
            source = expected[want]
            if source.outvars.index(want) != eq.outvars.index(got):
                return False
            if not self.rule.equivalent(source, eq):
                return False
            bindings.update(zip(source.outvars, eq.outvars, strict=True))
            return all(
                visit_input(a, b, bindings)
                for a, b in zip(source.invars, eq.invars, strict=True)
            )

        def visit_outputs(bindings: dict[core.Var, core.Var]) -> bool:
            """Try sibling expressions such as sin(x) and cos(x) with the same x."""
            for output in pattern.outvars:
                if output in bindings:
                    continue
                for candidate in self._producers:
                    trial = bindings.copy()
                    if visit_input(output, candidate, trial) and visit_outputs(trial):
                        return True
                return False

            return self._record(pattern, bindings, tree)

        bindings: dict[core.Var, core.Var] = {}
        return visit_input(root, result, bindings) and visit_outputs(bindings)

    def _record(
        self,
        pattern: core.Jaxpr,
        bindings: dict[core.Var, core.Var],
        tree: jax.tree_util.PyTreeDef,
    ) -> bool:
        """Keep a complete match only if its inputs are available before its outputs."""
        if not all(v in bindings for v in pattern.invars):
            return False
        inputs = tuple(bindings[v] for v in pattern.invars)
        outputs = tuple(bindings[v] for v in pattern.outvars if isinstance(v, core.Var))
        # We emit all results at the first use. Never move a read
        # before the operation that produced its input.
        first = min(self._positions[v] for v in outputs)
        if any(self._positions.get(v, -1) >= first for v in inputs):
            return False
        for v in outputs:
            # Do not discard a live sibling of a multi-result primitive.
            if any(
                other in self._producers and other not in outputs
                for other in self._producers[v].outvars
            ):
                return False
        self._claimed.update(
            value for var, value in bindings.items() if var not in pattern.invars
        )
        replacement = _Replacement(inputs, outputs, tree)
        self._replacements.update((v, replacement) for v in outputs)
        return True

    def _replacement_for(self, eq: core.JaxprEqn) -> _Replacement | None:
        """Look up the shared replacement for an operation with one or more outputs."""
        return self._replacements.get(eq.outvars[0]) if eq.outvars else None

    def _replace(self, match: _Replacement, values: dict[Any, Any]) -> None:
        """Run the rule once and bind each returned array to its original use."""
        result = self.rule.run(*(values[v] for v in match.inputs))
        leaves, tree = jax.tree.flatten(result)
        if tree != match.tree:
            raise TypeError(f"{self.rule.__name__}.run changed the output structure")
        for v, value in zip(match.outputs, leaves, strict=True):
            if jax.typeof(value) != v.aval:
                raise TypeError(
                    f"{self.rule.__name__}.run changed the output shape or dtype"
                )
            values[v] = value

    def _dependencies(self, graph: core.Jaxpr) -> tuple[set[core.Var], set[core.Var]]:
        """Find which values contribute to outputs, separately tracking uses inside holes."""
        live = {v for v in graph.outvars if isinstance(v, core.Var)}
        protected: set[core.Var] = set()
        for eq in reversed(graph.eqns):
            if eq.effects or live.intersection(eq.outvars):
                match = self._replacement_for(eq)
                target = protected if eq.primitive is _hole else live
                args = match.inputs if match is not None else eq.invars
                target.update(v for v in args if isinstance(v, core.Var))
            if protected.intersection(eq.outvars):
                protected.update(v for v in eq.invars if isinstance(v, core.Var))
        return live, protected

    def _emit(self, eq: core.JaxprEqn, values: dict[Any, Any]) -> None:
        """Ask JAX to record the original operation and save all its results."""
        operands = [
            v.val if isinstance(v, core.Literal) else values[v] for v in eq.invars
        ]
        primitive: Any = eq.primitive
        params = primitive.get_bind_params(eq.params)
        result = primitive.bind(*operands, **params)
        values.update(
            zip(
                eq.outvars,
                result if primitive.multiple_results else [result],
                strict=True,
            )
        )
