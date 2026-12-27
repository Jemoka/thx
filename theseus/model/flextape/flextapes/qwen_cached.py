"""Alternative reads and writes for a single cached delta update.

Reordering a sum can change the result, especially when entries cancel.
Each rule retains the outgoing matrix as well as the immediate output.
"""

from typing import Any, ClassVar
import jax
import jax.numpy as jnp
from jax import Array

from theseus.model.flextape import FlexTape


class TokenUpdate(FlexTape):
    r"""Define the single-token update shared by the cached state rules.

    When the model generates one token, it carries a matrix $S$ from the
    previous token. The key $k$ asks what value that matrix predicts.
    The model retains a fraction $r$ of the prediction and compares it with
    the actual value $v$. The update weight $\beta$ scales the difference
    to give the correction $z$.

    $$
    z=\beta(v-rkS),\qquad S'=rS+k^\top z,\qquad
    y=rqS+(qk^\top)z.
    $$

    The current token uses the query $q$ to compute $y$. The next token
    reads the updated matrix $S'$. This class defines the pattern shared
    by the rules below. It checks both results because the correction
    affects both the current output and what the next token reads.

    When selected directly, this rule uses the original calculation.
    Its subclasses change how the query and key read the matrix.

    References:
        [Gated Delta Networks](https://arxiv.org/abs/2412.06464) defines the gated update.
        ``GatedDeltaCore.delta_rule`` implements the single-token path.
    """

    read: ClassVar[str] = "original"
    outer: ClassVar[bool] = False

    @classmethod
    def match_inputs(cls, producers: Any) -> Any:
        """Derive all six operand types from the product of decay and state.

        Args:
            producers: Equations that define the program's variables.

        Yields:
            Types of the query, key, value, decay, update weight and state.
        """
        for op in producers.values():
            if op.primitive is not jax.lax.mul_p:
                continue
            scalar, state = (x.aval for x in op.invars)
            if (
                state.ndim < 3
                or scalar.shape != (*state.shape[:-2], 1, 1)
                or scalar.dtype != state.dtype
            ):
                continue
            row = state.update(shape=(*state.shape[:-2], 1, state.shape[-2]))
            value = state.update(shape=(*state.shape[:-2], 1, state.shape[-1]))
            yield row, row, value, scalar, scalar, state

    @staticmethod
    def match(
        q: Array, k: Array, v: Array, decay: Array, beta: Array, state: Array
    ) -> tuple[Array, Array]:
        """Recognize both uses of the same prediction error.

        Args:
            q: Query row.
            k: Key row.
            v: Value row.
            decay: Fraction of the old matrix to retain.
            beta: Weight of this update.
            state: Matrix before seeing this token.

        Returns:
            The output in token order and the updated matrix.
        """
        z = v * beta - (beta * decay) * (k @ state)
        y = decay * (q @ state) + jnp.sum(q * k, axis=-1, keepdims=True) * z
        return y.swapaxes(1, 2), decay * state + k.mT @ z

    @classmethod
    def run(
        cls, q: Array, k: Array, v: Array, decay: Array, beta: Array, state: Array
    ) -> tuple[Array, Array]:
        """Read the matrix before or after adding the prediction error.

        Args:
            q: Query row.
            k: Key row.
            v: Value row.
            decay: Fraction of the matrix to retain.
            beta: Weight of this update.
            state: Incoming matrix.

        Returns:
            The output in token order and the updated matrix.
        """
        if cls.read == "original":
            return cls.match(q, k, v, decay, beta, state)
        if cls.read == "paired":
            pred, read = jnp.split(jnp.concatenate((k, q), axis=-2) @ state, 2, axis=-2)
        elif cls.read == "reduce":
            pred = jnp.sum(k.mT * state, axis=-2, keepdims=True)
            read = jnp.sum(q.mT * state, axis=-2, keepdims=True)
        else:
            pred = k @ state
        z = v * beta - (beta * decay) * pred
        change = k.mT * z if cls.outer else k.mT @ z
        updated = state * decay + change
        if cls.read == "updated":
            y = q @ updated
        else:
            y = decay * read + jnp.sum(q * k, axis=-1, keepdims=True) * z
        return y.swapaxes(1, 2), updated


class ReduceRows(TokenUpdate):
    r"""Read each state column by summing its products with a query or key.

    The model reads the cached matrix $S$ twice. The key predicts
    the value, and the query contributes to the current output.
    Both operations multiply a single row $x$ by $S$.
    For each output column $j$, this FlexTape multiplies the entries in
    that column by the matching entries of $x$ and sums over rows $i$.

    $$
    (xS)_j=\sum_i x_i S_{ij}.
    $$

    Writing out the multiplication and sum gives the compiler a chance
    to combine them with nearby operations. A different summation order
    can change the prediction slightly. The next token can see that
    difference through the updated matrix.

    References:
        [Gated Delta Networks](https://arxiv.org/abs/2412.06464) defines the gated update.
        ``GatedDeltaCore.delta_rule`` implements the single-token path.
    """

    read = "reduce"


class ReduceRowsOuter(ReduceRows):
    r"""Also express the rank-one write as a broadcast product.

    The query and key read the cached matrix $S$ by summing over rows $i$,
    as in ``ReduceRows``. The model then updates the matrix with a single
    key row $k$ and a single correction row $z$. A matrix multiplication
    would sum just one term for each entry.

    $$
    (kS)_j=\sum_i k_i S_{ij},\qquad
    S'_{ij}=rS_{ij}+k_i z_j.
    $$

    This FlexTape pairs each key entry $k_i$ with every correction entry
    $z_j$. It adds their product to the fraction $r$ of the old entry
    that the model keeps. The compiler can combine these operations
    without a separate matrix multiplication. The sums used to read
    the matrix can still round differently.

    References:
        [Gated Delta Networks](https://arxiv.org/abs/2412.06464) defines the gated update.
        ``GatedDeltaCore.delta_rule`` implements the single-token path.
    """

    outer = True


class ReadUpdated(TokenUpdate):
    r"""Apply the query to the new state, avoiding a separate similarity sum.

    To produce $y$, the model usually reads the old matrix $S$ with
    the query $q$. It keeps a fraction $r$ of that result and adds
    the correction $z$ weighted by the dot product of $q$ and the key $k$.
    The model also writes the same correction into the next matrix $S'$.

    $$
    y=rqS+(qk^\top)z=q(rS+k^\top z)=qS'.
    $$

    This FlexTape reads $S'$ directly with $q$. The correction is already
    there, so the model can skip the dot product and the separate addition.
    The query must wait for the update to finish, and the result can
    round differently.

    References:
        [Gated Delta Networks](https://arxiv.org/abs/2412.06464) defines the gated update.
        ``GatedDeltaCore.delta_rule`` implements the single-token path.
    """

    read = "updated"


class ReadUpdatedOuter(ReadUpdated):
    r"""Read the new state after a broadcast rank-one write.

    For one token, the model updates the cached matrix $S$ using one
    key row $k$ and one correction row $z$. Each entry in row $i$ and
    column $j$ keeps a fraction $r$ of its old value. The update adds
    a single product to that entry.

    $$
    S'_{ij}=rS_{ij}+k_i z_j,\qquad y=qS'.
    $$

    This FlexTape multiplies all pairs of key and correction entries
    directly, avoiding a matrix multiplication with only one term per
    sum. The query $q$ reads the updated matrix $S'$ to produce $y$.
    That skips a separate dot product between the query and key, but the
    read must wait for the update and can round differently.

    References:
        [Gated Delta Networks](https://arxiv.org/abs/2412.06464) defines the gated update.
        ``GatedDeltaCore.delta_rule`` implements the single-token path.
    """

    outer = True


class ReadPair(TokenUpdate):
    r"""Use one product to evaluate both the query and the key.

    For one token, the model multiplies the key $k$ and the query $q$
    by the same cached matrix $S$ in two separate operations. This
    FlexTape places the key above the query and multiplies both rows
    by $S$ at once.

    $$
    \begin{bmatrix}k\\q\end{bmatrix}S
    =\begin{bmatrix}kS\\qS\end{bmatrix}.
    $$

    The first result helps predict the value. The second contributes
    to the current output. Combining the reads can save a separate
    matrix multiplication. Joining the rows may need a temporary array,
    and a different multiplication order can change rounding.

    References:
        [Gated Delta Networks](https://arxiv.org/abs/2412.06464) defines the gated update.
        ``GatedDeltaCore.delta_rule`` implements the single-token path.
    """

    read = "paired"
