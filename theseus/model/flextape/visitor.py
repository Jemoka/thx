"""Find and replace expressions while JAX records a function."""

from collections import defaultdict
from dataclasses import replace
from typing import Any, NamedTuple

import jax
import numpy as np
from jax.extend import core

from .base import FlexTape
from .hole import hole_p
from .slot import WHICH_BODIES_TO_VISIT_FROM_JAXPR, Capture, slot, slots


class _Match(NamedTuple):
    """Keep variable bindings and captured functions together while trying a match."""

    variables: dict[core.Var, core.Var]
    functions: dict[int, Capture]

    def _copy(self) -> "_Match":
        """Try an alternative without changing the match if it fails."""
        return _Match(self.variables.copy(), self.functions.copy())


class _Replacement(NamedTuple):
    """All outputs of one match share a single call to run."""

    inputs: tuple[core.Var, ...]
    input_tree: jax.tree_util.PyTreeDef
    outputs: tuple[core.Var, ...]
    tree: jax.tree_util.PyTreeDef
    captures: tuple[Capture, ...]

    @property
    def dependencies(self) -> tuple[core.Var, ...]:
        """Keep both explicit arguments and values used by closures live."""
        return self.inputs + tuple(v for fn in self.captures for v in fn.dependencies)


class Visitor:
    """Apply one FlexTape rule to a Jaxpr.

    A Jaxpr lists operations in the order they run. Each operation reads
    variables and writes its results to new variables. To find a squared
    ReLU, start at a square and look up which operation wrote its input.
    If that operation is ReLU, its input is the argument for the rule.

    Two matches can read the same intermediate, such as a gather feeding
    two projections. If either would replace an operation inside the other,
    the first match in program order wins. Record all replacements before
    rebuilding the function so a rule cannot match its own output.
    """

    def __init__(self, rule: type[FlexTape]) -> None:
        """Choose the rule to apply on each visit.

        Args:
            rule: The FlexTape that describes what to find and how to replace it.
        """
        self.rule = rule
        self._producers: dict[core.Var, core.JaxprEqn] = {}
        self._matched: set[core.Var] = set()
        self._replacements: dict[core.Var, _Replacement] = {}
        self._positions: dict[core.Var, int] = {}

    def visit(self, program: core.ClosedJaxpr) -> core.ClosedJaxpr:
        """Replace every independent match in the given function.

        For example, if the function returns two independent squared ReLUs,
        both become calls to the rule's ``run`` method. If it returns
        ``(hole(y), y)``, only the second use of ``y`` can change.

        Match the outer expression first, then visit each surviving loop,
        branch, checkpoint, JIT or shard map body with the same rule.

        Args:
            program: The operations and constants recorded by JAX.

        Returns:
            A Jaxpr with the replacements, or the original if nothing matched.

        Raises:
            TypeError: The replacement changed the output structure, shape or dtype.
        """
        self._matched.clear()
        self._replacements.clear()
        graph = program.jaxpr
        visible, _ = self._dependencies(graph)
        self._producers = {
            v: eq
            for eq in graph.eqns
            if eq.primitive is not hole_p
            and not eq.effects
            and visible.intersection(eq.outvars)
            for v in eq.outvars
        }

        self._positions = dict.fromkeys((*graph.constvars, *graph.invars), -1)
        self._positions.update(
            (v, i) for i, eq in enumerate(graph.eqns) for v in eq.outvars
        )
        # Trace once per input signature. Only try patterns that can produce
        # the shape and dtype of the value we are visiting.
        casts = defaultdict(set)
        for eq in slot.equations(graph):
            if eq.primitive is jax.lax.convert_element_type_p:
                output: Any = eq.outvars[0].aval
                if jax.numpy.issubdtype(output.dtype, jax.numpy.floating):
                    casts[output.shape].add(output.dtype)

        patterns = defaultdict(list)
        candidates = self.rule.match_inputs(self._producers) if self._producers else ()
        for inputs in dict.fromkeys(candidates):
            # A rule can require the exact value it checked in match_inputs.
            # Trace with its shape, then bind it before walking the pattern.
            leaves, input_tree = jax.tree.flatten(inputs)
            avals = jax.tree.unflatten(
                input_tree, [v.aval if isinstance(v, core.Var) else v for v in leaves]
            )
            for closed, shape in slot.patterns(self.rule.match, avals, casts):
                root = self._pattern_root(closed.jaxpr)
                if root is not None:
                    fixed = {
                        arg: v
                        for arg, v in zip(closed.jaxpr.invars, leaves, strict=True)
                        if isinstance(v, core.Var)
                    }
                    patterns[root.aval].append(
                        (
                            root,
                            closed.jaxpr,
                            fixed,
                            input_tree,
                            jax.tree.structure(shape),
                        )
                    )

        for result in self._producers:
            for pattern in patterns.get(result.aval, ()):
                if self._visit_expression(result, *pattern):
                    break
        # Match the enclosing expression first. Only visit bodies that
        # survive the rewrite, and never revisit a replacement's own code.
        live, protected = self._dependencies(graph)
        nested = {}
        for eq in graph.eqns:
            if (
                eq.primitive.name in WHICH_BODIES_TO_VISIT_FROM_JAXPR
                and (eq.effects or live.intersection(eq.outvars))
                and not (eq.effects and protected.intersection(eq.outvars))
                and self._replacement_for(eq) is None
            ):
                with eq.ctx.manager:
                    rewritten = self._visit_bodies(eq)
                if rewritten is not eq:
                    nested[eq] = rewritten
        if not self._replacements and not nested:
            return program

        def rebuild(*inputs: Any) -> list[Any]:
            """Record the rewritten function using JAX's own tracing machinery."""
            values = dict(zip(graph.constvars, program.consts, strict=True))
            values.update(zip(graph.invars, inputs, strict=True))
            originals = values.copy()
            for eq in graph.eqns:
                with eq.ctx.manager:
                    if protected.intersection(eq.outvars) or (
                        eq.primitive is hole_p and live.intersection(eq.outvars)
                    ):
                        self._emit(eq, originals)
                        # Share the original calculation until a replacement
                        # changes an input. Never repeat a side effect.
                        unchanged = (
                            eq not in nested
                            and self._replacement_for(eq) is None
                            and all(
                                isinstance(v, core.Literal)
                                or values.get(v) is originals[v]
                                for v in eq.invars
                            )
                        )
                        if eq.primitive is hole_p or eq.effects or unchanged:
                            values.update((v, originals[v]) for v in eq.outvars)
                            continue
                    if eq.effects or live.intersection(eq.outvars):
                        replacement = self._replacement_for(eq)
                        if replacement is None:
                            self._emit(nested.get(eq, eq), values)
                        elif replacement.outputs[0] not in values:
                            self._replace(replacement, values)
            return [
                v.val if isinstance(v, core.Literal) else values[v]
                for v in graph.outvars
            ]

        return jax.make_jaxpr(rebuild)(*program.in_avals)

    #### nested computations ####

    def _visit_bodies(self, eq: core.JaxprEqn) -> core.JaxprEqn:
        """Keep the operation's settings and rewrite each of its bodies independently."""
        params = dict(eq.params)

        def visit_body(body: Any) -> Any:
            if isinstance(body, tuple):
                branches = tuple(visit_body(branch) for branch in body)
                return (
                    body
                    if all(a is b for a, b in zip(body, branches, strict=True))
                    else branches
                )
            if isinstance(body, core.ClosedJaxpr):
                return Visitor(self.rule).visit(body)
            rewritten = Visitor(self.rule).visit(core.ClosedJaxpr(body, ()))
            # Checkpoints and shard maps take all constants as explicit inputs.
            # Leave them intact if the rule needs additional operands.
            return body if rewritten.consts else rewritten.jaxpr

        if eq.primitive.name == "shard_map":
            # Trace under the original mesh so collectives can resolve axis
            # names and JAX can check which values vary across devices.
            def local(*args: Any) -> Any:
                params["jaxpr"] = visit_body(params["jaxpr"])
                return tuple(
                    core.jaxpr_as_fun(core.ClosedJaxpr(params["jaxpr"], ()))(*args)
                )

            mapped = jax.shard_map(
                local,
                mesh=params["mesh"],
                axis_names=params["newly_manual_axes"],
                in_specs=params["in_specs"],
                out_specs=params["out_specs"],
                check_vma=params["check_vma"],
            )
            jax.make_jaxpr(mapped)(*(v.aval for v in eq.invars))
        else:
            for key in WHICH_BODIES_TO_VISIT_FROM_JAXPR[eq.primitive.name]:
                params[key] = visit_body(params[key])
        if all(
            params[key] is eq.params[key]
            for key in WHICH_BODIES_TO_VISIT_FROM_JAXPR[eq.primitive.name]
        ):
            return eq
        rewritten: core.JaxprEqn = eq.replace(params=params)
        return rewritten

    #### matching ####

    @staticmethod
    def _pattern_root(graph: core.Jaxpr) -> core.Var | None:
        """Start at the last returned operation so its inputs can identify earlier outputs."""
        if graph.effects or graph.constvars or not graph.outvars:
            return None
        if any(isinstance(v, core.Literal) or v in graph.invars for v in graph.outvars):
            return None
        for eq in reversed(graph.eqns):
            for v in eq.outvars:
                if v in graph.outvars:
                    return v
        return None

    def _visit_expression(
        self,
        result: core.Var,
        root: core.Var,
        pattern: core.Jaxpr,
        fixed: dict[core.Var, core.Var],
        input_tree: jax.tree_util.PyTreeDef,
        tree: jax.tree_util.PyTreeDef,
    ) -> bool:
        """Match every output with the same inputs before changing any of them."""
        expected = {v: eq for eq in pattern.eqns for v in eq.outvars}

        def visit_outputs(match: _Match) -> bool:
            """Try sibling expressions such as sin(x) and cos(x) with the same x."""
            for output in pattern.outvars:
                if output in match.variables:
                    continue
                for candidate in self._producers:
                    trial = match._copy()
                    if self._visit_input(
                        output, candidate, trial, expected
                    ) and visit_outputs(trial):
                        return True
                return False
            return self._record(pattern, match, input_tree, tree)

        match = _Match(fixed.copy(), {})
        return self._visit_input(root, result, match, expected) and visit_outputs(match)

    def _visit_input(
        self,
        want: Any,
        got: Any,
        match: _Match,
        expected: dict[core.Var, core.JaxprEqn],
    ) -> bool:
        """Follow each input back to its producer, respecting the output index."""
        bindings = match.variables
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
        if want not in expected:
            bindings[want] = got
            return True
        source = expected[want]
        if source.primitive is slot.marker:
            number = source.params["number"]
            find = (
                Capture.find_closures
                if source.params["allow_closure"]
                else Capture.find
            )
            for transform in find(
                got, source.invars, self._producers, self._replacements.keys()
            ):
                previous = match.functions.get(number)
                if previous is not None and not previous.same_as(transform):
                    continue
                trial = match._copy()
                trial.functions[number] = transform
                if all(
                    self._visit_input(arg, value, trial, expected)
                    for arg, value in zip(source.invars, transform.inputs, strict=True)
                ):
                    bindings.update(trial.variables)
                    match.functions.update(trial.functions)
                    bindings[want] = got
                    return True
            return False

        eq = self._producers.get(got)
        if eq is None or got in self._replacements or got in bindings.values():
            return False
        if source.outvars.index(want) != eq.outvars.index(got):
            return False
        if source.primitive is not eq.primitive:
            return False
        # Compare the surrounding operation exactly. Only a body containing
        # a slot can differ, and its outputs must match in order.
        for key in WHICH_BODIES_TO_VISIT_FROM_JAXPR.get(source.primitive.name, ()):
            bodies = jax.tree.leaves(source.params[key])
            if not any(
                step.primitive is slot.marker
                for body in bodies
                for step in slot.equations(body)
            ):
                continue
            actual = jax.tree.leaves(eq.params[key])
            if len(bodies) != len(actual) or not all(
                self._match_body(left, right, match)
                for left, right in zip(bodies, actual, strict=True)
            ):
                return False
            source = source.replace(params={**source.params, key: eq.params[key]})
        if not self.rule.equivalent(source, eq):
            return False
        bindings.update(zip(source.outvars, eq.outvars, strict=True))
        return all(
            self._visit_input(a, b, match, expected)
            for a, b in zip(source.invars, eq.invars, strict=True)
        )

    def _match_body(self, pattern: Any, body: Any, match: _Match) -> bool:
        """Bind local arguments by position and share only the captured functions."""
        if type(pattern) is not type(body):
            return False
        # A sibling branch can be fixed even when another contains a slot.
        if not any(eq.primitive is slot.marker for eq in slot.equations(pattern)):
            return self.rule.equal(pattern, body)
        if isinstance(pattern, core.ClosedJaxpr):
            if not self.rule.equal(pattern.consts, body.consts):
                return False
            pattern, body = pattern.jaxpr, body.jaxpr
        if pattern.effects or body.effects or len(pattern.outvars) != len(body.outvars):
            return False
        local = _Match({}, match.functions)
        for left, right in (
            (pattern.constvars, body.constvars),
            (pattern.invars, body.invars),
        ):
            if [v.aval for v in left] != [v.aval for v in right]:
                return False
            local.variables.update(zip(left, right, strict=True))

        nested = Visitor(self.rule)
        nested._producers = {
            v: eq for eq in body.eqns if eq.primitive is not hole_p for v in eq.outvars
        }
        expected = {v: eq for eq in pattern.eqns for v in eq.outvars}
        return all(
            nested._visit_input(a, b, local, expected)
            for a, b in zip(pattern.outvars, body.outvars, strict=True)
        )

    def _record(
        self,
        pattern: core.Jaxpr,
        match: _Match,
        input_tree: jax.tree_util.PyTreeDef,
        tree: jax.tree_util.PyTreeDef,
    ) -> bool:
        """Keep a complete match only if its inputs are available before its outputs."""
        bindings = match.variables
        captures = tuple(match.functions[i] for i in sorted(match.functions))
        if not all(v in bindings for v in pattern.invars):
            return False
        inputs = tuple(bindings[v] for v in pattern.invars)
        outputs = tuple(bindings[v] for v in pattern.outvars if isinstance(v, core.Var))
        replacement = _Replacement(inputs, input_tree, outputs, tree, captures)
        # A multi-output match can reach back to an earlier operation.
        # It may read that operation again, but cannot replace it.
        if self._matched.intersection(outputs):
            return False
        # We emit all results at the first use. Never move a read
        # before the operation that produced its input.
        first = min(self._positions[v] for v in outputs)
        # A variable defined only inside a nested body is unavailable here.
        if any(
            self._positions.get(v, first) >= first for v in replacement.dependencies
        ):
            return False
        for v in outputs:
            # Do not discard a live sibling of a multi-result primitive.
            if any(
                other in self._producers and other not in outputs
                for other in self._producers[v].outvars
            ):
                return False
        self._matched.update(
            value for var, value in bindings.items() if var not in pattern.invars
        )
        for capture in captures:
            for eq in capture.operations:
                self._matched.update(eq.outvars)
        self._replacements.update((v, replacement) for v in outputs)
        return True

    def _replacement_for(self, eq: core.JaxprEqn) -> _Replacement | None:
        """Look up the shared replacement for an operation with one or more outputs."""
        return self._replacements.get(eq.outvars[0]) if eq.outvars else None

    def _replace(self, match: _Replacement, values: dict[Any, Any]) -> None:
        """Run the rule once and bind each returned array to its original use."""
        # Bind the current tracers so gradients reach the original weights.
        captures = tuple(
            replace(fn, bound_values=tuple(values[v] for v in fn.dependencies))
            if fn.dependencies
            else fn
            for fn in match.captures
        )
        with slots.bind(captures):
            args = jax.tree.unflatten(
                match.input_tree, [values[v] for v in match.inputs]
            )
            result = self.rule.run(*args)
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
                target = protected if eq.primitive is hole_p else live
                args = match.dependencies if match is not None else eq.invars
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
