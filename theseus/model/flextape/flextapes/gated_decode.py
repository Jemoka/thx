"""Avoid padded expert inputs when decoding short batches."""

from collections.abc import Iterable, Mapping
from types import SimpleNamespace
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax.extend import core

from theseus.model.flextape import FlexTape
from theseus.model.moe.base import MoE

Array = jax.Array


class ActiveExperts(FlexTape):
    r"""Read only the matrices chosen by the router.

    During generation, the router may send a token to just a few experts.
    The usual implementation pads every expert's input to the same length,
    so even an idle expert multiplies rows of zeros by its matrices.

    This rule looks up the gate, up and down matrices $G$, $U$ and $D$ for
    each requested expert $e$ and applies them to the token row $x$. The
    circled dot multiplies corresponding features.

    $$
    f_e(x) = \bigl(\operatorname{SiLU}(xG_e) \odot (xU_e)\bigr) D_e
    $$

    Each request $a$ pairs token $t_a$ with expert $e_a$ and weight $r_a$.
    The model limits how many requests each expert can accept. Only requests
    in the accepted set $A$ contribute to the output $y_i$ for token $i$.

    $$
    v_a = f_{e_a}(x_{t_a}), \qquad
    y_i = \sum_{\substack{a\in A \\ t_a=i}} r_a v_a
    $$

    This rule targets short batches. If many tokens choose the same
    expert, JAX may copy its matrices many times. Summing the outputs in a
    different order can change rounding. When asked for derivatives, JAX
    uses the original padded calculation.

    References:
        ``theseus.model.moe.base.MoE._pack_assignments`` determines which
        requests fit. ``theseus.model.layers.mlp.QwenMLP`` defines the expert.
    """

    NICE = -17
    _cast_selected = False

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Connect top-k selections to candidate expert matrices.

        Args:
            producers: Operations that produced the values in the function.

        Yields:
            Token rows, router weights and indices, and three expert matrices.
        """
        tokens, routes, matrices = set(), set(), set()
        for eq in producers.values():
            if eq.primitive.name == "top_k":
                routes.add(tuple(v.aval for v in eq.outvars))
            elif eq.primitive.name == "reshape":
                x: Any = eq.invars[0].aval
                if x.ndim == 3 and getattr(eq.outvars[0].aval, "shape", None) == (
                    x.shape[0] * x.shape[1],
                    x.shape[-1],
                ):
                    tokens.add(x)
            elif eq.primitive.name == "dot_general":
                rhs = eq.invars[1]
                w: Any = rhs.aval
                if w.ndim != 3:
                    continue
                if cls._cast_selected:
                    source = producers.get(rhs) if isinstance(rhs, core.Var) else None
                    if (
                        source is None
                        or source.primitive.name != "convert_element_type"
                    ):
                        continue
                    w = source.invars[0].aval
                matrices.add(w)
        for x in tokens:
            for rates, ids in routes:
                if (
                    not isinstance(ids, jax.core.ShapedArray)
                    or ids.ndim != 2
                    or ids.shape[0] != x.shape[0] * x.shape[1]
                ):
                    continue
                for matrix in matrices:
                    if not cls._cast_selected and x.dtype != matrix.dtype:
                        continue
                    e, width, hidden = matrix.shape
                    down = matrix.update(shape=(e, hidden, width))
                    if width == x.shape[-1] and down in matrices:
                        yield x, rates, ids, matrix, matrix, down

    @staticmethod
    def match(
        x: Array, weights: Array, ids: Array, g: Array, u: Array, d: Array
    ) -> Array:
        """Find a packed mixture of SwiGLU experts with one slot per token.

        Args:
            x: Input sequences.
            weights: Router weights for each token.
            ids: Expert indices paired with the weights.
            g: Gate matrices, one per expert.
            u: Up matrices.
            d: Down matrices.

        Returns:
            The weighted sum of expert outputs for every token.
        """
        rows, valid, experts, slots, tokens, rates, keep = ActiveExperts._pack(
            x, weights, ids, g.shape[0]
        )
        outputs = jnp.where(valid, ActiveExperts._project(rows, g, u, d), 0)
        owner = cast(MoE, SimpleNamespace(num_experts=g.shape[0]))
        return MoE._combine_expert_outputs(
            owner, outputs, experts, slots, tokens, rates, keep, ids.shape[0]
        ).reshape(x.shape)

    @staticmethod
    @jax.custom_jvp
    def run(
        x: Array, weights: Array, ids: Array, g: Array, u: Array, d: Array
    ) -> Array:
        """Apply the selected matrices directly to the requested token rows.

        Args:
            x: Input sequences.
            weights: Router weights.
            ids: Selected expert indices.
            g: Gate matrices.
            u: Up matrices.
            d: Down matrices.

        Returns:
            The weighted sum for each token.
        """
        return ActiveExperts._decode(x, weights, ids, g, u, d)

    @staticmethod
    def _project(x: Array, g: Array, u: Array, d: Array) -> Array:
        """Apply the gate, up and down matrices independently for each expert."""
        dims = (((2,), (1,)), ((0,), (0,)))
        gate = jax.lax.dot_general(x, g, dims)
        up = jax.lax.dot_general(x, u, dims)
        return jax.lax.dot_general(jax.vmap(jax.nn.silu)(gate) * up, d, dims)

    @staticmethod
    def _pack(
        x: Array, weights: Array, ids: Array, count: int
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        """Use the model's stable routing order and capacity of one slot per token."""
        owner = cast(MoE, SimpleNamespace(num_experts=count))
        return MoE._pack_assignments(
            owner, x.reshape(-1, x.shape[-1]), weights, ids, ids.shape[0]
        )

    @staticmethod
    def _outputs(
        rows: Array, experts: Array, tokens: Array, g: Array, u: Array, d: Array
    ) -> Array:
        """Read each request's three matrices and cast them to the input type."""
        selected = (w[experts].astype(rows.dtype) for w in (g, u, d))
        return ActiveExperts._project(rows[tokens, None, :], *selected)[:, 0, :]

    @classmethod
    def _decode(
        cls, x: Array, weights: Array, ids: Array, g: Array, u: Array, d: Array
    ) -> Array:
        """Combine the selected outputs in the original routing order."""
        _, _, experts, _, tokens, rates, keep = cls._pack(x, weights, ids, g.shape[0])
        rows = x.reshape(-1, x.shape[-1])
        values = cls._outputs(rows, experts, tokens, g, u, d)
        updates = jnp.where(
            keep[:, None], values * rates[:, None].astype(values.dtype), 0
        )
        return jnp.zeros_like(rows).at[tokens].add(updates).reshape(x.shape)

    @classmethod
    def _derivative(cls, inputs: Any, tangents: Any) -> Any:
        """Differentiate the original packed expression for this rule."""
        return jax.jvp(cls.match, inputs, tangents)


ActiveExperts.run.defjvp(ActiveExperts._derivative)


class BroadcastExperts(ActiveExperts):
    r"""Show every expert the short batch, then gather only requested outputs.

    When several tokens choose the same expert, looking up its matrices for
    each token can duplicate large arrays. For a short batch, this rule
    gives every expert the same matrix $X$ of token rows. Each expert $e$
    applies its gate, up and down matrices $G$, $U$ and $D$ once to produce
    $V_e$. The circled dot multiplies corresponding features.

    $$
    V_e = \bigl(\operatorname{SiLU}(X G_e) \odot (X U_e)\bigr) D_e
    $$

    The router assigns each request $a$ an expert $e_a$ and a weight $r_a$.
    Of the requests for token $i$, only those that fit the experts' capacity
    belong to $A(i)$. The rule reads row $i$ from each of those experts and
    sums the weighted rows.

    $$
    y_i = \sum_{a\in A(i)} r_a V_{e_a,i}
    $$

    The experts can read the original token rows without first rearranging
    and padding them. They still compute outputs for tokens that never
    requested them. The final sum can round differently. JAX uses the
    original padded calculation for derivatives.

    References:
        ``theseus.model.moe.base.MoE._combine_expert_outputs`` reads
        packed slots. This variant reads the original token rows instead.
    """

    @staticmethod
    @jax.custom_jvp
    def run(
        x: Array, weights: Array, ids: Array, g: Array, u: Array, d: Array
    ) -> Array:
        """Broadcast the inputs instead of copying a matrix per assignment.

        Args:
            x: Input sequences.
            weights: Router weights.
            ids: Selected expert indices.
            g: Gate matrices.
            u: Up matrices.
            d: Down matrices.

        Returns:
            The weighted sum for each token.
        """
        return BroadcastExperts._decode(x, weights, ids, g, u, d)

    @staticmethod
    def _outputs(
        rows: Array, experts: Array, tokens: Array, g: Array, u: Array, d: Array
    ) -> Array:
        """Gather requested outputs after applying every expert to the batch."""
        inputs = jnp.broadcast_to(rows, (g.shape[0], *rows.shape))
        return ActiveExperts._project(inputs, g, u, d)[experts, tokens]


BroadcastExperts.run.defjvp(BroadcastExperts._derivative)


class CastSelected(ActiveExperts):
    r"""Select expert weights before converting them to the activation dtype.

    The model can store expert matrices in a different type from the token
    features. Converting every matrix to the feature type wastes work when a
    short batch uses only a few experts. For each request $a$, this rule
    selects expert $e_a$ from each array of matrices $W$ before applying the
    conversion $C$.

    $$
    [C(W)]_{e_a} = C(W_{e_a})
    $$

    For token $x_i$, the router gives each request $a$ a weight $r_a$. Only
    requests in $A(i)$ fit within the experts' capacity. The rule applies
    the converted gate, up and down matrices $G_a$, $U_a$ and $D_a$ and
    combines the accepted outputs. The circled dot multiplies corresponding
    features.

    $$
    y_i = \sum_{a\in A(i)} r_a
    \bigl(\operatorname{SiLU}(x_i G_a) \odot (x_i U_a)\bigr) D_a
    $$

    Repeated requests can copy and convert the same matrix many times. The
    final sum can round differently. JAX uses the original conversions and
    padded calculation for derivatives.

    References:
        ``theseus.model.moe.shared.SharedGatedMoE`` supplies the routed
        experts. ``theseus.model.moe.base.MoE._pack_assignments`` determines
        the retained assignments.
    """

    _cast_selected = True

    @staticmethod
    def match(
        x: Array, weights: Array, ids: Array, g: Array, u: Array, d: Array
    ) -> Array:
        """Find expert projections that cast stored matrices before use.

        Args:
            x: Input sequences.
            weights: Router weights.
            ids: Selected expert indices.
            g: Stored gate matrices.
            u: Stored up matrices.
            d: Stored down matrices.

        Returns:
            The weighted sum for each token.
        """
        return ActiveExperts.match(
            x, weights, ids, g.astype(x.dtype), u.astype(x.dtype), d.astype(x.dtype)
        )

    @staticmethod
    @jax.custom_jvp
    def run(
        x: Array, weights: Array, ids: Array, g: Array, u: Array, d: Array
    ) -> Array:
        """Cast only the matrices requested by the router.

        Args:
            x: Input sequences.
            weights: Router weights.
            ids: Selected expert indices.
            g: Stored gate matrices.
            u: Stored up matrices.
            d: Stored down matrices.

        Returns:
            The weighted sum for each token.
        """
        return CastSelected._decode(x, weights, ids, g, u, d)


CastSelected.run.defjvp(CastSelected._derivative)
