"""Return fixed-capacity expert outputs to their original tokens."""

from collections.abc import Iterable, Mapping
from functools import partial
from inspect import unwrap
from types import SimpleNamespace
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
from jax import Array
from jax.extend import core

from theseus.model.flextape import FlexTape

from theseus.registry import flextape

from .routemoe_layout import Layout


@flextape("gather_expert_gradients")
class GatherExpertGradients(FlexTape):
    r"""Keep the weighted scatter and gather its gradients by expert.

    Each expert has room for $C$ tokens. Each place in that buffer is called a
    slot. Once the expert fills up, the model points every subsequent request at
    the last slot and sets its contribution to zero.

    For token $t$, the router assigns a weight $w_{tj}$ to each choice $j$. The
    set $A_t$ contains the choices the experts accepted. Each accepted choice
    has its own slot $a(t,j)$ in the expert outputs $O$. The token output is
    $y_t$, and $g_t$ is the gradient of the loss $L$ with respect to $y_t$.

    $$
    y_t=\sum_{j\in A_t}w_{tj}O_{a(t,j)},\qquad
    \frac{\partial L}{\partial O_{a(t,j)}}=w_{tj}g_t.
    $$

    JAX sees several requests for the last slot and can add their gradients
    together. Only one request actually used that slot. This FlexTape looks up
    that request and reads its gradient directly. Empty slots get zero. The
    forward pass still adds the weighted outputs to each token, and JAX still
    computes the weight gradients.

    The rule assumes valid expert numbers and finite weights. Its custom
    backward pass does not support ``jax.jvp``. Wrapping the output in ``hole``
    keeps the original calculation available for forward-mode differentiation.

    References:
        ``theseus.model.moe.base.MoE._combine_expert_outputs`` weights
        the accepted outputs and scatters them into tokens.
        [MegaBlocks](https://arxiv.org/abs/2211.15841) describes grouping
        tokens by expert and restoring token order. The gradient lookup
        here uses the fixed capacity of theseus experts.
    """

    _order: ClassVar[str] = "stable"
    _method: ClassVar[str] = "scatter_vjp"

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Find token counts and widths from the final scatter.

        Args:
            producers: The operations that produced each array.

        Returns:
            Compatible expert outputs, weights and integer choices.
        """
        sizes = {
            eq.invars[0].aval.shape
            for eq in producers.values()
            if eq.primitive is jax.lax.scatter_add_p
            and isinstance(eq.invars[0].aval, jax.core.ShapedArray)
            and eq.invars[0].aval.ndim == 2
        }
        if not sizes:
            return ()
        arrays = {
            v.aval
            for eq in producers.values()
            for v in eq.invars
            if isinstance(v, core.Var) and isinstance(v.aval, jax.core.ShapedArray)
        }
        return (
            (out, w, ids)
            for ids in arrays
            if ids.ndim == 2 and ids.size and ids.dtype == jnp.int32
            for w in arrays
            if w.shape == ids.shape and jnp.issubdtype(w.dtype, jnp.floating)
            for out in arrays
            if out.ndim == 3
            and out.size
            and (ids.shape[0], out.shape[2]) in sizes
            and jnp.issubdtype(out.dtype, jnp.floating)
        )

    @staticmethod
    def match(out: Array, w: Array, ids: Array) -> Array:
        """Match the model's slot mask, routing weights and token scatter.

        Args:
            out: Expert outputs indexed by expert, slot and feature.
            w: Routing weights for each token's choices.
            ids: Expert numbers for those choices.

        Returns:
            One weighted output per token.
        """
        from theseus.model.moe.base import MoE

        cfg = SimpleNamespace(num_experts=out.shape[0])
        n = w.shape[0]
        _, valid, *meta = unwrap(MoE._pack_assignments)(
            cfg, jnp.zeros((n, out.shape[-1]), out.dtype), w, ids, out.shape[1]
        )
        result: Array = unwrap(MoE._combine_expert_outputs)(
            cfg, jnp.where(valid, out, 0), *meta, n
        )
        return result

    @classmethod
    def run(cls, out: Array, w: Array, ids: Array) -> Array:
        """Add the weighted expert outputs for each token.

        Args:
            out: Expert outputs indexed by expert, slot and feature.
            w: Routing weights for each token's choices.
            ids: Expert numbers for those choices.

        Returns:
            One weighted output per token.
        """
        e, c, h = out.shape
        n, k = w.shape
        method = cls._method
        if method in ("recompute", "slot_dw"):
            result: Array = cls._saved_combine(method, out, w, Layout._build(ids, e, c))
            return result
        if method in ("scatter_vjp", "read_vjp"):
            m = Layout._build(ids, e, c)
            if method == "scatter_vjp":
                rows = cls._read(False, jnp.where(m.valid[..., None], out, 0), m)
                scaled = rows * w.ravel()[m.order, None].astype(out.dtype)
                return (
                    jnp.zeros((n, h), out.dtype)
                    .at[m.order // k]
                    .add(jnp.where(m.keep[:, None], scaled, 0))
                )
            rows = cls._read(True, out, m)
        else:
            address = Layout._assigned_rows(e, c, cls._order, ids)
            flat = out.reshape(-1, h)
            if method == "mask":
                rows = jnp.where((address < flat.shape[0])[..., None], flat[address], 0)
            else:
                rows = flat.at[address].get(
                    mode="fill", fill_value=0, unique_indices=True
                )
        weights = w.astype(out.dtype)
        if method == "dot":
            return jnp.einsum("nk,nkd->nd", weights, rows)
        return (rows * weights[..., None]).sum(1)

    @staticmethod
    @partial(jax.custom_vjp, nondiff_argnums=(0,))
    def _read(gather: bool, y: Array, m: Layout) -> Array:
        """Read each output in token order or in the original expert order."""
        if gather:
            return m._read_outputs(y)
        return y[m.expert, m.slot]

    @staticmethod
    def _read_fwd(gather: bool, y: Array, m: Layout) -> tuple[Array, Layout]:
        """Save each slot's position for the backward pass."""
        return GatherExpertGradients._read(gather, y, m), m

    @staticmethod
    def _read_bwd(gather: bool, m: Layout, grad: Array) -> tuple[Array, None]:
        """Read the gradient of the one accepted choice that used each slot."""
        pos = m.by_slot if gather else m.sorted_position
        rows = grad.reshape(-1, grad.shape[-1])[pos]
        return jnp.where(m.valid[..., None], rows, 0), None

    @staticmethod
    @partial(jax.custom_vjp, nondiff_argnums=(0,))
    def _saved_combine(mode: str, out: Array, w: Array, m: Layout) -> Array:
        """Gather and sum by token while preserving the expert activation dtype."""
        return (m._read_outputs(out) * w.astype(out.dtype)[..., None]).sum(1)

    @staticmethod
    def _forward(
        mode: str, out: Array, w: Array, m: Layout
    ) -> tuple[Array, tuple[Array, Array, Layout]]:
        """Save the expert outputs, routing weights and slot indices for the backward pass."""
        return GatherExpertGradients._saved_combine(mode, out, w, m), (out, w, m)

    @staticmethod
    def _backward(
        mode: str, res: tuple[Array, Array, Layout], dy: Array
    ) -> tuple[Array, Array, None]:
        """Compute weight gradients by summing over features in token or expert order."""
        out, w, m = res
        token = m.by_slot // w.shape[1]
        source = dy[token]
        per_slot = source * w.ravel()[m.by_slot, None].astype(out.dtype)
        dout = jnp.where(m.valid[..., None], per_slot, 0)
        if mode == "slot_dw":
            local = jax.lax.reduce_sum(source * out, axes=(2,)).ravel()
            dw = local.at[m.by_token].get(
                mode="fill", fill_value=0, unique_indices=True
            )
        else:
            dw = jax.lax.reduce_sum(m._read_outputs(out) * dy[:, None, :], axes=(2,))
        return dout, dw.astype(w.dtype), None


GatherExpertGradients._read.defvjp(
    GatherExpertGradients._read_fwd, GatherExpertGradients._read_bwd
)
GatherExpertGradients._saved_combine.defvjp(
    GatherExpertGradients._forward, GatherExpertGradients._backward
)


class SumExpertRows(GatherExpertGradients):
    r"""Read retained rows in token order and sum across choices.

    A token can go to several experts. The model adds their weighted outputs to
    the same row, so several writes can target that row at once.

    For token $t$, choice $j$ has a finite weight $w_{tj}$ and an expert output
    row $r_{tj}$. A dropped choice gets a row of zeros. The token output is

    $$
    y_t=\sum_j w_{tj}r_{tj}.
    $$

    This FlexTape reads all the rows for a token together. It sums the weighted
    rows before writing one result for the token. The new order of addition can
    change rounding.

    References:
        ``theseus.model.moe.base.MoE._combine_expert_outputs`` weights
        the accepted outputs and scatters them into tokens.
        [MetaShuffling](https://pytorch.org/blog/metashuffling-accelerating-llama-4-moe-inference/)
        describes restoring token order while combining expert contributions.
    """

    _method = "sum"


class SumScannedRows(SumExpertRows):
    r"""Count prior choices of each expert with a prefix sum.

    The model sorts expert choices to find the output row for each token. A
    running count can locate that row directly. If choice $i$ went to expert
    $e_i$, its row number $s_i$ is the number of earlier choices of that expert.

    $$
    s_i=\sum_{h\le i}\mathbf{1}[e_h=e_i]-1.
    $$

    This FlexTape keeps a column for each expert. Each choice adds one to its
    expert's count. Subtracting one excludes the current choice. The weighted
    sum reads row $s_i$, or zero if the expert was already full. Avoiding the
    sort costs one count per choice per expert.

    References:
        ``theseus.model.moe.base.MoE._combine_expert_outputs`` weights
        the accepted outputs and scatters them into tokens.
    """

    _order = "scan"


class SumBlockedRows(SumExpertRows):
    r"""Compute each assignment's rank in blocks of 32.

    A token's expert output sits in the row numbered by how many choices reached
    that expert earlier. The model usually sorts all choices to find those rows.

    This FlexTape divides the choices into blocks of 32. Choice $i$ goes to
    expert $e_i$ in block $b$. Each count $n_{a,e}$ records how many choices in
    block $a$ went to expert $e$. The row number is

    $$
    s_i=\sum_{a<b}n_{a,e_i}+\sum_{h=32b}^{i-1}\mathbf{1}[e_h=e_i].
    $$

    The first sum counts earlier blocks. The second compares choice $i$ with its
    predecessors in the same block. The token's weighted sum can then read each
    accepted row directly. This avoids sorting at the cost of storing block
    counts and comparing choices within each block.

    References:
        ``theseus.model.moe.base.MoE._combine_expert_outputs`` weights
        the accepted outputs and scatters them into tokens.
    """

    _order = "tile"


class SumPackedRows(SumExpertRows):
    r"""Sort a single integer encoding expert and arrival number.

    To return outputs to the right tokens, the model needs both the expert
    number $e_i$ and the original position $i$ of each choice. Sorting can move
    both numbers for every choice.

    This FlexTape fits the pair into one integer $q_i$. The smallest power of
    two larger than every position, $P$, leaves just enough low bits for $i$.

    $$
    q_i=P e_i+i,\qquad
    (e_i,i)=(\lfloor q_i/P\rfloor,q_i\bmod P).
    $$

    Sorting the integers groups choices by expert and preserves arrival order
    within each group. The rule recovers each position to put the expert outputs
    back in token order for the weighted sum. If a key could exceed the signed
    32-bit range, the rule sorts pairs and preserves ties.

    References:
        ``theseus.model.moe.base.MoE._combine_expert_outputs`` weights
        the accepted outputs and scatters them into tokens.
    """

    _order = "word"


class MaskExpertRows(SumExpertRows):
    r"""Mask dropped rows explicitly after gathering.

    When an expert fills up, later choices have no output to include in a
    token's weighted sum. The model normally points those choices at the last
    slot and removes their contribution after weighting.

    This FlexTape treats all expert outputs $O$ as one table of $M$ rows. It
    gives each choice a nonnegative address $a$ and puts dropped choices beyond
    the last row.

    $$
    r(a)=\begin{cases}O_a & a<M,\\ 0 & a\ge M.\end{cases}
    $$

    The rule checks the address after reading the table and selects zero for a
    dropped choice. The compiler can combine that check with the multiplication
    by the routing weight. The weights must be finite because zero times a
    nonfinite weight can produce NaN.

    References:
        ``theseus.model.moe.base.MoE._combine_expert_outputs`` weights
        the accepted outputs and scatters them into tokens.
    """

    _method = "mask"


class ContractExpertRows(SumExpertRows):
    r"""Contract the routing weights and expert rows with a batched dot.

    The model multiplies each expert output by a routing weight and adds the
    result to its token. For token $t$, choice $j$ has weight $w_{tj}$. Its
    expert output has value $r_{tjh}$ at feature $h$, or zero if the choice was
    dropped. The combined feature is

    $$
    y_{th}=\sum_j w_{tj}r_{tjh}=(w_t^\top r_t)_h.
    $$

    This FlexTape arranges the outputs for each token as a matrix. One batched
    operation multiplies each token's weight vector by its matrix. That can
    avoid storing each product before adding it. The dot product may accumulate
    at a different precision, changing rounding.

    References:
        ``theseus.model.moe.base.MoE._combine_expert_outputs`` weights
        the accepted outputs and scatters them into tokens.
    """

    _method = "dot"


class GatherBothWays(SumExpertRows):
    r"""Read by token in forward and by expert in reverse.

    Several experts can contribute to one token, but each occupied expert slot
    belongs to exactly one accepted choice. This lets the two passes look up the
    same assignment in opposite directions.

    For token $t$, accepted choice $j$ has weight $w_{tj}$ and occupies slot
    $a(t,j)$ in the expert outputs $O$. The token reads row $r_{tj}$. The
    backward pass receives the gradient $g_t$ of the loss $L$ with respect to
    that token's output.

    $$
    r_{tj}=O_{a(t,j)},\qquad
    \frac{\partial L}{\partial O_s}=w_{tj}g_t
    \quad\text{where }(t,j)=a^{-1}(s).
    $$

    The forward pass reads rows by token and sums them with their weights. The
    backward pass starts from slot $s$ and looks up the token and choice that
    occupied it. Neither pass needs several writes to the same row. Dropped
    choices and empty slots contribute zero. The sum can round differently, and
    the custom backward pass requires reverse-mode differentiation.

    References:
        ``theseus.model.moe.base.MoE._combine_expert_outputs`` weights
        the accepted outputs and scatters them into tokens.
        [MegaBlocks](https://arxiv.org/abs/2211.15841) describes the
        permutation between token order and expert order.
    """

    _method = "read_vjp"


class RegatherExpertRows(SumExpertRows):
    r"""Read outputs again in backward instead of saving a copy.

    The forward pass reads expert outputs $O$ in token order to form a weighted
    sum. JAX can keep those reordered rows until the backward pass needs them
    for the weight gradients.

    For token $t$, accepted choice $j$ uses slot $a(t,j)$. The gradient of the
    loss $L$ with respect to weight $w_{tj}$ is a dot product of the token's
    output gradient $g_t$ and the expert row.

    $$
    \frac{\partial L}{\partial w_{tj}}=\langle g_t,O_{a(t,j)}\rangle.
    $$

    This FlexTape saves the original expert outputs, the weights and the slot
    indices. It reads the rows again during the backward pass, trading another
    read for the memory a reordered copy would occupy. Dropped choices get zero
    gradient. The rule requires reverse-mode differentiation.

    References:
        ``theseus.model.moe.base.MoE._combine_expert_outputs`` weights
        the accepted outputs and scatters them into tokens.
        [MoEBlaze](https://arxiv.org/abs/2601.05296) motivates saving
        fewer intermediate activations during expert dispatch.
    """

    _method = "recompute"


class ExpertWeightGradients(SumExpertRows):
    r"""Compute weight gradients in expert order before returning to tokens.

    To compute a routing weight's gradient, JAX needs one dot product across the
    features of an expert output. Moving a whole row into token order for that
    calculation can cost much more data movement than moving the single number
    it produces.

    Expert slot $s$ holds output $O_s$ for token $t(s)$. The token's output
    gradient for loss $L$ is $g_t$. Choice $j$ of token $t$ uses slot $a(t,j)$
    and weight $w_{tj}$. Each occupied slot produces one number $d_s$.

    $$
    d_s=\langle g_{t(s)},O_s\rangle,\qquad
    \frac{\partial L}{\partial w_{tj}}=d_{a(t,j)}.
    $$

    This FlexTape reads the token gradients in expert order and computes each
    dot product there. Only the resulting weight gradients need to move back
    into token order. Empty slots still cost a dot product. Dropped choices get
    zero gradient. The rule requires reverse-mode differentiation.

    References:
        ``theseus.model.moe.base.MoE._combine_expert_outputs`` weights
        the accepted outputs and scatters them into tokens.
        [MoEBlaze](https://arxiv.org/abs/2601.05296) motivates reducing
        intermediate storage. Computing the dot by slot is the local rewrite.
    """

    _method = "slot_dw"
