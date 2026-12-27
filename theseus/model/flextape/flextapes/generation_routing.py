"""Keep the last routed token without changing which expert requests fit."""

from functools import partial
from inspect import unwrap
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array, lax

from theseus.model.flextape import FlexTape
from theseus.model.moe.base import MoE
from .generation import Graph, Inputs, SplitProjection
from .generation_layers import TokenLayer


class LastRouted(FlexTape):
    r"""Apply just the experts selected by the last token of each prompt.

    Each expert can accept only $c$ requests. The model considers prompts in batch
    order, then tokens in prompt order, then each token's choices in order. A
    request $i$ for expert $e_i$ gets slot $r_i$, the number of earlier requests
    for that expert. For a final token $x$, its requests $I$ carry weights $w_i$.

    $$
    r_i=\sum_{j<i}\mathbf{1}[e_j=e_i],\qquad
    y=\sum_{\substack{i\in I\\ r_i<c}} w_i F_{e_i}(x).
    $$

    This FlexTape counts earlier requests so full experts still reject the same
    choices. It runs only the experts $F$ chosen by final tokens and combines
    accepted results in the model's expert order. Earlier tokens skip the expert
    calculations. Smaller products and the order of addition can affect rounding.
    JAX uses the original calculation for derivatives.

    References:
        theseus.model.moe.base.MoE._pack_assignments defines stable slot
        order and overflow. Its _combine_expert_outputs method computes
        the weighted sum.
    """

    NICE = -18

    @staticmethod
    def _capacity(ids: Array, experts: int) -> int:
        """Use the standard unit capacity rounded up to 128 slots per expert."""
        return min(
            ids.shape[0], 128 * ((ids.size + 128 * experts - 1) // (128 * experts))
        )

    @staticmethod
    def _pack(x: Array, ids: Array, rates: Array, experts: int) -> Any:
        """Reuse the model's stable ordering, capacity and overflow mask."""
        owner = SimpleNamespace(num_experts=experts)
        return unwrap(MoE._pack_assignments)(
            owner,
            x.reshape(-1, x.shape[-1]),
            rates,
            ids,
            LastRouted._capacity(ids, experts),
        )

    @staticmethod
    def _combine(x: Array, values: Array, meta: tuple[Array, ...]) -> Array:
        """Scatter weighted expert outputs back into the original token order."""
        output: Array = unwrap(MoE._combine_expert_outputs)(
            None, values, *meta, x.shape[0] * x.shape[1]
        )
        return output.reshape(x.shape)[:, -1:, :]

    @staticmethod
    @partial(jax.custom_jvp, nondiff_argnums=(0,))
    def _selected(rule: type["LastRouted"], *args: Array) -> Array:
        """Run the chosen inference path and retain the source derivative."""
        return rule._evaluate(*args)

    @staticmethod
    def _selected_jvp(rule: type["LastRouted"], primals: Any, tangents: Any) -> Any:
        """Keep the original full contractions when differentiating prefill."""
        return rule._selected(rule, *primals), jax.jvp(rule.match, primals, tangents)[1]

    @classmethod
    def match_inputs(cls, producers: Graph) -> Inputs:
        """Look for a router and expert weights feeding a final token slice.

        Args:
            producers: Operations in the forward pass.

        Yields:
            Input sequences, expert choices, weights and three expert matrices.
        """
        choices = {
            (eq.outvars[1].aval, eq.outvars[0].aval)
            for eq in producers.values()
            if eq.primitive.name == "top_k" and eq.outvars[0].aval.ndim == 2
        }
        for x in dict.fromkeys(v.aval for v in SplitProjection._last_rows(producers)):
            # This router flattens batch and time in that order.
            if x.ndim != 3:
                continue
            for eq in producers.values():
                if eq.primitive is not lax.dot_general_p:
                    continue
                tokens, w = (v.aval for v in eq.invars[:2])
                if tokens.ndim != 3 or w.ndim != 3 or w.shape[1] != x.shape[-1]:
                    continue
                for ids, rates in choices:
                    if ids.shape[0] == x.shape[0] * x.shape[1] and tokens.shape[
                        1
                    ] == LastRouted._capacity(ids, w.shape[0]):
                        yield (
                            x,
                            ids,
                            rates,
                            w,
                            w,
                            w.update(shape=(w.shape[0], w.shape[2], w.shape[1])),
                        )

    @staticmethod
    def match(
        x: Array, ids: Array, rates: Array, g: Array, u: Array, d: Array
    ) -> Array:
        """Pack and evaluate the original experts before selecting the last rows.

        Args:
            x: Token features grouped by batch and time.
            ids: Chosen expert indices for each flattened token.
            rates: Corresponding mixture weights.
            g: Gate matrices.
            u: Expansion matrices.
            d: Output matrices.

        Returns:
            The final routed update in each sequence.
        """
        rows, valid, *meta = LastRouted._pack(x, ids, rates, g.shape[0])
        values = jnp.where(valid, TokenLayer.gated(rows, g, u, d), 0)
        return LastRouted._combine(x, values, tuple(meta))

    @classmethod
    def run(
        cls, x: Array, ids: Array, rates: Array, g: Array, u: Array, d: Array
    ) -> Array:
        """Preserve earlier capacity claims while reducing final-token work.

        Args:
            x: Token features grouped by batch and time.
            ids: Expert choices for every token, including earlier ones.
            rates: Corresponding mixture weights.
            g: Gate matrices.
            u: Expansion matrices.
            d: Output matrices.

        Returns:
            One routed update per sequence, retaining the token axis.
        """
        return LastRouted._selected(cls, x, ids, rates, g, u, d)

    @staticmethod
    def _rank(ids: Array, last: Array, experts: int) -> Array:
        """Count earlier requests in the original row-major order."""
        position = last[:, None] * ids.shape[1] + jnp.arange(ids.shape[1])
        same = ids.reshape(-1) == ids[last][..., None]
        return (same & (jnp.arange(ids.size) < position[..., None])).sum(-1)

    @staticmethod
    def _values(
        x: Array,
        ids: Array,
        rates: Array,
        expert: Array,
        rank: Array,
        g: Array,
        u: Array,
        d: Array,
    ) -> Array:
        """Read only the requested matrices and evaluate one row per request."""
        rows = jnp.repeat(x[:, -1:, :], ids.shape[1], axis=0)
        chosen = expert.reshape(-1)
        values = TokenLayer.gated(rows, g[chosen], u[chosen], d[chosen])
        return values.reshape(*expert.shape, x.shape[-1])

    @classmethod
    def _evaluate(
        cls, x: Array, ids: Array, rates: Array, g: Array, u: Array, d: Array
    ) -> Array:
        """Restore stable expert order and scatter the surviving contributions."""
        batch, length, width = x.shape
        last = jnp.arange(batch) * length + length - 1
        chosen = ids[last]
        order = jnp.argsort(chosen, stable=True, axis=-1)
        expert = jnp.take_along_axis(chosen, order, axis=-1)
        rank = jnp.take_along_axis(cls._rank(ids, last, g.shape[0]), order, axis=-1)
        score = jnp.take_along_axis(rates[last], order, axis=-1).astype(x.dtype)
        values = cls._values(x, ids, rates, expert, rank, g, u, d)
        keep = rank < LastRouted._capacity(ids, g.shape[0])
        weighted = jnp.where(keep[..., None], values * score[..., None], 0)
        tokens = jnp.repeat(jnp.arange(batch), ids.shape[1])
        return (
            jnp.zeros((batch, width), x.dtype)
            .at[tokens]
            .add(weighted.reshape(-1, width))[:, None, :]
        )


LastRouted._selected.defjvp(LastRouted._selected_jvp)


class LastBank(LastRouted):
    r"""Evaluate every expert on final rows to avoid gathering large matrices.

    Looking up three large weight matrices for each expert choice can move more
    data than reading the expert outputs. This FlexTape runs every expert $F_e$ on
    the last token $x_b$ of each prompt $b$ and stores the results in $Y$.

    $$
    Y_{e,b}=F_e(x_b),\qquad v_{b,k}=Y_{e_{b,k},b}.
    $$

    For choice $k$, the rule reads the output $v$ for the requested expert
    $e_{b,k}$ from $Y$. It uses the same capacity checks and weights as
    LastRouted. This saves the matrix lookups at the cost of running experts the
    token never requested.

    References:
        [From Tokens to Layers](https://arxiv.org/abs/2510.08055) studies
        repeated expert weight reads during prefill. Its approach schedules
        layers. This rule changes the products inside one layer.
    """

    @staticmethod
    def _values(
        x: Array,
        ids: Array,
        rates: Array,
        expert: Array,
        rank: Array,
        g: Array,
        u: Array,
        d: Array,
    ) -> Array:
        """Select the requested results after the batched matrix products."""
        rows = jnp.broadcast_to(x[:, -1], (g.shape[0], x.shape[0], x.shape[-1]))
        return TokenLayer.gated(rows, g, u, d)[expert, jnp.arange(x.shape[0])[:, None]]


class LastHistogram(LastRouted):
    r"""Count requests per prompt before accumulating across prompts.

    LastRouted checks every earlier request for each choice of the last token.
    This rule counts requests once per prompt $i$ and expert $e$ in a table $n$.
    In prompt $b$, the last token's choices form a list $a$. Its choice $k$ asks
    for expert $e$.

    $$
    r_{b,k}=\sum_{i\le b} n_{i,e}
    -\sum_{j\ge k}\mathbf{1}[a_j=e].
    $$

    The first sum counts requests through the end of prompt $b$. The second
    removes the current choice and any later choices for that same expert. The
    remainder $r_{b,k}$ is the number of requests ahead of this one, even when an
    expert appears twice. The table costs one count per prompt and expert.

    References:
        theseus.model.moe.base.MoE._pack_assignments establishes the stable
        order that the counts reproduce.
    """

    @staticmethod
    def _rank(ids: Array, last: Array, experts: int) -> Array:
        """Subtract later choices in the same row, including repeated experts."""
        chosen = ids[last]
        counts = jax.nn.one_hot(
            ids.reshape(last.size, -1), experts, dtype=jnp.int32
        ).sum(axis=1)
        through = jnp.take_along_axis(counts.cumsum(axis=0), chosen, axis=-1)
        same = chosen[:, :, None] == chosen[:, None, :]
        return through - jnp.triu(same).sum(axis=-1)


class LastBankHistogram(LastBank, LastHistogram):
    r"""Use per-prompt counts and evaluate every expert on the final rows.

    For each prompt $b$, this rule needs the experts chosen by the final token
    $x_b$ and the space left in each expert. It counts requests in a table $n$ by
    prompt $i$ and expert. Choice $k$ requests expert $e_k$ with weight $w_k$.

    $$
    \begin{aligned}
    r_k &= \sum_{i\le b}n_{i,e_k}-\sum_{j\ge k}\mathbf{1}[e_j=e_k],\\
    Y_{e,b} &= F_e(x_b),\\
    y_b &= \sum_{k:\,r_k<c}w_k Y_{e_k,b}.
    \end{aligned}
    $$

    The rule counts requests through prompt $b$ and subtracts the current and
    later choices of the same expert to find slot $r_k$. It stores each expert's
    output $F_e(x_b)$ in $Y$ and combines only the choices that fit within
    capacity $c$. This avoids repeated counts and weight lookups, but stores both
    tables and evaluates unrequested experts.

    References:
        theseus.model.moe.base.MoE._pack_assignments defines the slot limit.
        LastHistogram provides the counts and LastBank computes the table.
    """


class LastExpertSlots(LastRouted):
    r"""Keep the full expert computation and select just the final outputs.

    After experts finish, the model normally sends their outputs back to every
    token. This rule keeps the original expert outputs $Y$ and looks up just the
    final token's choices. For choice $k$, expert $e_k$ has capacity $c$, and slot
    $r_k$ counts the requests ahead of it.

    $$
    v_k=Y_{e_k,\min(r_k,c-1)},\qquad
    y=\sum_{k:\,r_k<c}w_k v_k.
    $$

    The rule limits the index to the last valid slot $c-1$ so each read is safe.
    Only choices that fit contribute their output $v_k$ with weight $w_k$. This
    skips combining results for earlier tokens, though the experts still process
    them.

    References:
        theseus.model.moe.base.MoE._combine_expert_outputs performs the
        full gather, weighting and scatter that this rule shortens.
    """

    @staticmethod
    def _values(
        x: Array,
        ids: Array,
        rates: Array,
        expert: Array,
        rank: Array,
        g: Array,
        u: Array,
        d: Array,
    ) -> Array:
        """Read each final token's slot from the original expert outputs."""
        rows, valid, *_ = LastRouted._pack(x, ids, rates, g.shape[0])
        bank = jnp.where(valid, TokenLayer.gated(rows, g, u, d), 0)
        return bank[expert, jnp.minimum(rank, rows.shape[1] - 1)]


class LastExpertMatrices(LastRouted):
    r"""Evaluate all experts on final rows while keeping the original scatter.

    The model assigns requests to expert slots before computing any outputs. This
    FlexTape keeps those assignments but runs each expert $F_e$ only on the last
    token $x_b$ of each prompt $b$. The set $S$ records the prompt, expert and
    slot $r$ for each accepted final request.

    $$
    Y_{e,b}=F_e(x_b),\qquad
    P_{e,r}=\sum_{b:\,(b,e,r)\in S}Y_{e,b}.
    $$

    The rule copies the requested results from $Y$ into their original slots in
    $P$ and leaves other slots at zero. The model can then combine results in its
    usual order. Earlier tokens skip the expert products, though every expert
    still processes every final token.

    References:
        theseus.model.moe.base.MoE._pack_assignments gives each request
        its slot. Its _combine_expert_outputs method restores token order.
    """

    @classmethod
    def _evaluate(
        cls, x: Array, ids: Array, rates: Array, g: Array, u: Array, d: Array
    ) -> Array:
        """Put final results into the original slots, masking all overflow."""
        batch, length, width = x.shape
        rows, _, *meta = LastRouted._pack(x, ids, rates, g.shape[0])
        expert, slot, token, _, keep = meta
        selected = jnp.nonzero(token % length == length - 1, size=batch * ids.shape[1])[
            0
        ]
        chosen = expert[selected]
        tail = jnp.broadcast_to(x[:, -1], (g.shape[0], batch, width))
        values = TokenLayer.gated(tail, g, u, d)[chosen, token[selected] // length]
        kept = jnp.where(keep[selected, None], values, 0)
        packed = jnp.zeros_like(rows).at[chosen, slot[selected]].add(kept)
        return LastRouted._combine(x, packed, tuple(meta))
