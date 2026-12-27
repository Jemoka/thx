"""Send tokens to fixed-capacity experts in arrival order."""

from collections.abc import Iterable, Mapping
from functools import partial
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
from jax import Array
from jax.extend import core

from theseus.model.flextape import FlexTape

from .routemoe_layout import Layout


class GatherTokens(FlexTape):
    r"""Read tokens by expert slot instead of scattering them by token.

    Each expert has a fixed number of rows, called slots, in its input buffer
    $B$. The model fills them in arrival order. When an expert is full, every
    later choice adds a row of zeros to the last slot. Those writes can compete
    with the real update.

    Each occupied slot $s$ of expert $e$ belongs to one token $a(e,s)$. With
    token rows $x$, the updated buffer is

    $$
    B'_{es}=B_{es}+
    \begin{cases}x_{a(e,s)} & \text{occupied},\\0 & \text{empty}.\end{cases}
    $$

    This FlexTape starts from each slot and looks up the token to read. It adds
    one row per slot, even if many tokens chose a full expert. Repeated choices
    keep their arrival order. The rule assumes valid expert numbers.

    References:
        ``theseus.model.moe.base.MoE._pack_assignments`` assigns
        slots and scatters accepted token rows.
        [ScatterMoE](https://arxiv.org/abs/2403.08245) motivates avoiding
        extra copies during token dispatch. This rule keeps padded slots.
    """

    _order: ClassVar[str] = "stable"
    _method: ClassVar[str] = "read"

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Use the scatter destination to infer expert count and capacity.

        Args:
            producers: The operations that produced each array.

        Returns:
            Compatible token arrays, expert choices and destination buffers.
        """
        buffers = {
            eq.invars[0].aval
            for eq in producers.values()
            if eq.primitive is jax.lax.scatter_add_p
            and isinstance(eq.invars[0].aval, jax.core.ShapedArray)
            and eq.invars[0].aval.ndim == 3
        }
        if not buffers:
            return ()
        matrices = {
            v.aval
            for eq in producers.values()
            for v in eq.invars
            if isinstance(v, core.Var)
            and isinstance(v.aval, jax.core.ShapedArray)
            and v.aval.ndim == 2
        }
        return (
            (x, ids, buf)
            for buf in buffers
            if buf.size
            for x in matrices
            if x.shape[1] == buf.shape[2] and x.dtype == buf.dtype
            for ids in matrices
            if ids.size and ids.shape[0] == x.shape[0] and ids.dtype == jnp.int32
        )

    @staticmethod
    def match(x: Array, ids: Array, buffer: Array) -> Array:
        """Match the scatter into the model's expert input buffer.

        Args:
            x: One row per token.
            ids: Expert choices for each token.
            buffer: Destination indexed by expert, slot and feature.

        Returns:
            The buffer with the accepted token rows added.
        """
        e, c, _ = buffer.shape
        flat = ids.reshape(-1).astype(jnp.int32)
        token = jnp.broadcast_to(
            jnp.arange(x.shape[0], dtype=jnp.int32)[:, None], ids.shape
        ).reshape(-1)
        order = jnp.argsort(flat, stable=True)
        expert = flat[order]
        counts = jnp.bincount(expert, length=e)
        offsets = jnp.cumsum(counts, dtype=jnp.int32) - counts
        rank = jnp.arange(flat.size, dtype=jnp.int32) - offsets[expert]
        rows = jnp.where((rank < c)[:, None], x[token[order]], 0)
        return buffer.at[expert, jnp.minimum(rank, c - 1)].add(rows)

    @classmethod
    def run(cls, x: Array, ids: Array, buffer: Array) -> Array:
        """Copy each accepted token to its assigned slot.

        Args:
            x: One row per token.
            ids: Expert choices for each token.
            buffer: Destination indexed by expert, slot and feature.

        Returns:
            The buffer with the accepted token rows added.
        """
        e, c, h = buffer.shape
        k = ids.shape[1]
        if cls._method in ("read_vjp", "scatter_vjp"):
            packed: Array = cls._pack(
                cls._method == "read_vjp", x, Layout._build(ids, e, c)
            )
        elif cls._method == "drop":
            address = Layout._assigned_rows(e, c, cls._order, ids)
            payload = jnp.broadcast_to(x[:, None, :], (*ids.shape, h))
            packed = (
                jnp.zeros((e * c, h), x.dtype)
                .at[address]
                .set(payload, mode="drop", unique_indices=True)
                .reshape(buffer.shape)
            )
        else:
            assignment, valid = Layout._slot_order(e, c, cls._order, ids)
            if cls._method == "fill":
                packed = x.at[jnp.where(valid, assignment // k, x.shape[0])].get(
                    mode="fill", fill_value=0
                )
            else:
                packed = jnp.where(valid[..., None], x[assignment // k], 0)
        return buffer + packed

    @staticmethod
    @partial(jax.custom_vjp, nondiff_argnums=(0,))
    def _pack(gather: bool, x: Array, m: Layout) -> Array:
        """Copy token rows into expert slots."""
        k = m.by_token.shape[1]
        if gather:
            return jnp.where(m.valid[..., None], x[m.by_slot // k], 0)
        rows = jnp.where(m.keep[:, None], x[m.order // k], 0)
        return (
            jnp.zeros((*m.valid.shape, x.shape[-1]), x.dtype)
            .at[m.expert, m.slot]
            .add(rows)
        )

    @staticmethod
    def _pack_fwd(gather: bool, x: Array, m: Layout) -> tuple[Array, Layout]:
        """Save the slot indices so each token can find its gradients later."""
        return GatherTokens._pack(gather, x, m), m

    @staticmethod
    def _pack_bwd(gather: bool, m: Layout, grad: Array) -> tuple[Array, None]:
        """Sum the gradient rows that correspond to a token."""
        return m._read_outputs(grad).sum(1), None


GatherTokens._pack.defvjp(GatherTokens._pack_fwd, GatherTokens._pack_bwd)


class GatherTokenGradients(GatherTokens):
    r"""Gather rows in both directions and sum gradients per token.

    A token can be sent to more than one expert. Each expert reads the same
    input row $x_t$ for token $t$. In the backward pass, JAX can end up writing
    several gradients to that same row.

    The set $S_t$ contains all the expert slots occupied by the token. Each slot
    $s$ contributes a gradient $g_s$ of the loss $L$.

    $$
    \frac{\partial L}{\partial x_t}=\sum_{s\in S_t}g_s.
    $$

    This FlexTape looks up the token for each occupied slot in the forward pass.
    In the backward pass, it looks up all slots for a token and sums their
    gradients before writing the result once. Changing the addition order can
    change rounding. This rule requires reverse-mode differentiation.

    References:
        ``theseus.model.moe.base.MoE._pack_assignments`` assigns
        slots and scatters accepted token rows.
    """

    _method = "read_vjp"


class ScatterThenGather(GatherTokens):
    r"""Keep the forward scatter and gather token gradients.

    A token can go to several experts, so several experts can contribute to the
    same token gradient. The model sends row $x_t$ of token $t$ to slot $a(t,j)$
    in buffer $B$ for each accepted choice $j$ in $A_t$. The backward pass
    receives the gradient $g_s$ of loss $L$ for each slot $s$.

    $$
    B'_{a(t,j)}=B_{a(t,j)}+x_t\quad(j\in A_t),\qquad
    \frac{\partial L}{\partial x_t}=\sum_{j\in A_t}g_{a(t,j)}.
    $$

    This FlexTape keeps the original writes into the expert buffer. During the
    backward pass, each token reads the gradients from its slots and sums them
    locally. That avoids several writes to the same token gradient but can
    change rounding. The rule requires reverse-mode differentiation.

    References:
        ``theseus.model.moe.base.MoE._pack_assignments`` assigns
        slots and scatters accepted token rows.
    """

    _method = "scatter_vjp"


class SortPackedChoices(GatherTokens):
    r"""Pack the expert and arrival numbers into one integer before sorting.

    The model sorts choices by expert while keeping the original order of
    choices for the same expert. The sort can move two integers for every
    choice, the expert number $e_i$ and the arrival number $i$.

    For $N$ choices numbered from zero, this FlexTape encodes the pair in a
    single integer $q_i$.

    $$
    P=2^{\lceil\log_2 N\rceil},\qquad q_i=P e_i+i.
    $$

    The power of two $P$ leaves enough low bits for every arrival number.
    Sorting these integers groups choices by expert and puts earlier arrivals
    first. If a key could exceed the signed 32-bit range, the rule falls back to
    sorting pairs in arrival order within each expert.

    References:
        ``theseus.model.moe.base.MoE._pack_assignments`` assigns
        slots and scatters accepted token rows.
    """

    _order = "word"


class CountBeforeSort(GatherTokens):
    r"""Let the compiler count assignments while sorting them.

    The model first sorts choices by expert and then counts how many slots each
    expert needs. Sorting changes the order of the choices but cannot change
    those counts. For choice $i$ of expert $e_i$, the count $n_e$ for expert $e$
    is the same after any reordering $\pi$.

    $$
    n_e=\sum_i\mathbf{1}[e_i=e]=\sum_i\mathbf{1}[e_{\pi(i)}=e].
    $$

    This FlexTape counts choices in their original order. The count no longer
    has to wait for the sort, so the compiler can schedule both operations
    together. The rule uses both results to read the tokens for each expert.

    References:
        ``theseus.model.moe.base.MoE._pack_assignments`` assigns
        slots and scatters accepted token rows.
    """

    _order = "parallel"


class FillUnusedSlots(GatherTokens):
    r"""Use the gather's fill value to zero unoccupied slots.

    Experts may receive fewer tokens than they have slots. A straightforward
    implementation reads a token for every slot and then zeros every feature of
    the unused rows.

    For a table $x$ with $N$ tokens, this FlexTape gives occupied slots their
    token index $t$ and empty slots the first index outside the table, $N$.

    $$
    r(t)=\begin{cases}x_t & 0\le t<N,\\0 & t=N.\end{cases}
    $$

    JAX can fill an out-of-range read with zero. The read itself now produces
    the right row for an empty slot, so the rule needs no separate check across
    all its features.

    References:
        ``theseus.model.moe.base.MoE._pack_assignments`` assigns
        slots and scatters accepted token rows.
        [jax.Array.at](https://docs.jax.dev/en/latest/_autosummary/jax.Array.at.html)
        documents fill mode for out-of-bounds reads.
    """

    _method = "fill"


class WriteUniqueSlots(GatherTokens):
    r"""Write each retained slot once and drop overflow writes.

    The model gives each of $E$ experts room for $C$ tokens. Once an expert
    fills up, later choices all add zeros to its last row. Even these zero
    updates can force JAX to handle competing writes.

    Choice $i$ goes to expert $e_i$ after $s_i$ earlier arrivals there. This
    FlexTape gives every choice its own destination $a_i$.

    $$
    a_i=\begin{cases}C e_i+s_i & s_i<C,\\ EC+i & s_i\ge C.\end{cases}
    $$

    Accepted choices write their rows once. Each dropped choice gets a distinct
    address outside the buffer, where JAX ignores the write. Because no two
    addresses coincide, JAX can write the rows without adding them together.

    References:
        ``theseus.model.moe.base.MoE._pack_assignments`` assigns
        slots and scatters accepted token rows.
        [jax.Array.at](https://docs.jax.dev/en/latest/_autosummary/jax.Array.at.html)
        documents dropping out-of-bounds writes and the unique-index promise.
    """

    _method = "drop"


class WriteBlockedSlots(WriteUniqueSlots):
    r"""Count arrivals in blocks before writing each slot once.

    The model sorts choices by expert to find each token's destination. This
    FlexTape counts earlier choices of the same expert in two steps.

    Choice $i$ goes to expert $e_i$ in block $b$ of 32 choices. The count
    $n_{a,e}$ records how often block $a$ chose expert $e$. The slot number
    $s_i$ determines the destination $d_i$ when the expert has room for that
    choice within its capacity $C$.

    $$
    s_i=\sum_{a<b}n_{a,e_i}+\sum_{h=32b}^{i-1}\mathbf{1}[e_h=e_i],
    \qquad d_i=C e_i+s_i\quad(s_i<C).
    $$

    The first sum counts earlier blocks. The second counts earlier matches in
    the current block. The rule writes each accepted row once and drops later
    arrivals when the expert fills up. The block comparisons take extra space
    but avoid sorting the batch.

    References:
        ``theseus.model.moe.base.MoE._pack_assignments`` assigns
        slots and scatters accepted token rows.
    """

    _order = "tile"


class WriteScannedSlots(WriteUniqueSlots):
    r"""Count arrivals with a prefix sum before writing each slot once.

    To place a token, the model needs to know how many earlier choices went to
    the same expert. This FlexTape replaces a sort with a running count for each
    expert.

    At choice $i$, the count $n_{ie}$ includes every choice of expert $e$ so
    far. Since the current choice already counted toward its expert $e_i$, its
    slot number $s_i$ is one less than that count.

    $$
    n_{ie}=\sum_{h\le i}\mathbf{1}[e_h=e],\qquad s_i=n_{i,e_i}-1.
    $$

    Each choice writes its row once if its slot fits within the expert's
    capacity $C$. This avoids sorting, but the running counts take space for
    every combination of choice and expert.

    References:
        ``theseus.model.moe.base.MoE._pack_assignments`` assigns
        slots and scatters accepted token rows.
    """

    _order = "scan"


class ReadBlockedSlots(GatherTokens):
    r"""Invert the blockwise arrival counts to read rows by slot.

    The model sorts choices by expert before moving token rows. This FlexTape
    finds each choice's slot by counting earlier matches, then records which
    choice belongs to each slot in a table $A$.

    Choice $i$ selects expert $e_i$ in block $b$ of 32 choices. The count
    $p_{b,e}$ includes every earlier block's choices of expert $e$. For a slot
    $s_i$ below capacity,

    $$
    s_i=p_{b,e_i}+\sum_{h=32b}^{i-1}\mathbf{1}[e_h=e_i],
    \qquad A_{e_i,s_i}=i.
    $$

    Only the current block needs individual comparisons. Each occupied slot then
    reads the token named by its entry in $A$. The rule writes a table of small
    integer indices to avoid sorting all choices together.

    References:
        ``theseus.model.moe.base.MoE._pack_assignments`` assigns
        slots and scatters accepted token rows.
    """

    _order = "tile"


class ReadFirstArrivals(GatherTokens):
    r"""Use stable top-k on each expert's mask to find its earliest tokens.

    An expert with $C$ slots accepts the first $C$ choices that selected it. The
    model normally finds those choices by sorting the entire batch.

    This FlexTape gives expert $e$ a row of scores $m_e$. Entry $i$ is one if
    choice $i$ selected that expert, $e_i=e$, and zero otherwise.

    $$
    m_{ei}=\mathbf{1}[e_i=e],\qquad
    (v_e,I_e)=\operatorname{TopK}(m_e,C).
    $$

    JAX returns earlier indices first when scores tie. The indices $I_e$ with a
    score of one in $v_e$ therefore identify the earliest matching tokens. A
    zero marks an empty slot. This uses one score per expert per choice. If
    capacity exceeds the number of choices, the rule uses the original sort.

    References:
        ``theseus.model.moe.base.MoE._pack_assignments`` assigns
        slots and scatters accepted token rows.
        [jax.lax.top_k](https://docs.jax.dev/en/latest/_autosummary/jax.lax.top_k.html)
        documents the lower-index tie break used to preserve arrival order.
    """

    _order = "top"
