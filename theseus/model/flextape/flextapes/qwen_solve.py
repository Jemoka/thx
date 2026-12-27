"""Alternative schedules for A X = B with unit lower triangular A.

Changing the order of the products can change floating-point rounding.
Explicit inverses require well-conditioned systems. The reverse-only rules
use custom VJPs, so forward-mode differentiation is unavailable.
"""

from typing import Any, Callable
import jax
import jax.numpy as jnp
from jax import Array
from theseus.model.flextape import FlexTape


class TriangularSystem(FlexTape):
    r"""Recognize only unit lower triangular solves with the matrix on the left.

    The solver finds the unknown matrix $X$ in the equation below. Each column of
    $B$ supplies the values on the right of one system of equations. The solver
    reads only the entries below the diagonal of the stored matrix $L$. It treats
    the diagonal as ones and everything above it as zeros. Adding the identity
    matrix $I$ to the strictly lower part of $L$ gives the matrix $A$ the solver
    actually uses.

    $$
    A=I+\operatorname{tril}(L,-1),\qquad AX=B.
    $$

    The rules below rely on those fixed entries. For example, changing a stored
    diagonal entry cannot change the solution. This matcher checks the solver
    settings so the rules leave systems with a variable diagonal or a different
    triangle alone.

    References:
        [DeltaNet](https://arxiv.org/abs/2406.06484) introduces the triangular chunk system.
        ``GatedDeltaCore.delta_rule`` solves the gated version.
    """

    @staticmethod
    def _solve(a: Array, b: Array) -> Array:
        """Ignore the diagonal and upper triangle as in the source solve."""
        return jax.lax.linalg.triangular_solve(
            a, b, left_side=True, lower=True, unit_diagonal=True
        )

    @staticmethod
    def _multiply(x: Array, y: Array) -> Array:
        """Avoid rounding the solve to a lower matrix multiplication precision."""
        return jnp.matmul(x, y, precision=jax.lax.Precision.HIGHEST)

    @staticmethod
    def _inverse(a: Array) -> Array:
        """Solve against the identity for every matrix in the batch."""
        return TriangularSystem._solve(
            a, jnp.broadcast_to(jnp.eye(a.shape[-1], dtype=a.dtype), a.shape)
        )

    @staticmethod
    def _implicit(operator: Callable[[Array], Array] | None) -> Any:
        """Differentiate A X = B once, then solve for dX with the same operator."""

        @jax.custom_jvp
        def apply(a: Array, b: Array) -> Array:
            """Apply one inverse to all columns, or use the source solve."""
            return (
                TriangularSystem._solve(a, b)
                if operator is None
                else TriangularSystem._multiply(operator(a), b)
            )

        @apply.defjvp
        def tangent(inputs: Any, tangents: Any) -> tuple[Array, Array]:
            """The diagonal is constant, so only the strict lower part contributes."""
            a, b = inputs
            da, db = tangents
            m = None if operator is None else operator(a)
            x = (
                TriangularSystem._solve(a, b)
                if m is None
                else TriangularSystem._multiply(m, b)
            )
            residual = db - TriangularSystem._multiply(jnp.tril(da, -1), x)
            return x, TriangularSystem._solve(
                a, residual
            ) if m is None else TriangularSystem._multiply(m, residual)

        return apply

    @staticmethod
    def _substitute(a: Array, b: Array) -> Array:
        """Solve the top rows first and remove their contribution from the rest."""
        n = a.shape[-1] // 2
        if not n:
            return TriangularSystem._solve(a, b)
        x = TriangularSystem._solve(a[..., :n, :n], b[..., :n, :])
        y = TriangularSystem._solve(
            a[..., n:, n:],
            b[..., n:, :] - TriangularSystem._multiply(a[..., n:, :n], x),
        )
        return jnp.concatenate((x, y), axis=-2)

    @staticmethod
    def _reverse(forward: Callable[[Array, Array], Array], method: str) -> Any:
        """Apply one transpose solve for both input gradients."""
        apply = jax.custom_vjp(forward)

        def save(a: Array, b: Array) -> Any:
            """Keep the solution unless it will be recomputed."""
            x = forward(a, b)
            return x, (a, b if method == "recompute" else x)

        def backward(saved: Any, dy: Array) -> tuple[Array, Array]:
            """Compute dB = A⁻ᵀ dX and dA = −dB Xᵀ below the diagonal."""
            a, x = saved
            if method == "recompute":
                x = forward(a, x)
            if method == "inverse":
                db = TriangularSystem._multiply(TriangularSystem._inverse(a).mT, dy)
            elif method == "right":
                db = jax.lax.linalg.triangular_solve(
                    a, dy.mT, left_side=False, lower=True, unit_diagonal=True
                ).mT
            else:
                db = jax.lax.linalg.triangular_solve(
                    a,
                    dy,
                    left_side=True,
                    lower=True,
                    unit_diagonal=True,
                    transpose_a=True,
                )
            return -jnp.tril(TriangularSystem._multiply(db, x.mT), -1), db

        apply.defvjp(save, backward)
        return apply

    @classmethod
    def match_inputs(cls, producers: Any) -> Any:
        """Try the two actual operands of each solve instead of all pairs.

        Args:
            producers: Operations that produced each value in the program.

        Yields:
            The coefficient matrix and right-hand side types.
        """
        for eq in producers.values():
            if eq.primitive is jax.lax.linalg.triangular_solve_p:
                a, b = (x.aval for x in eq.invars)
                if a.ndim == b.ndim and jnp.issubdtype(a.dtype, jnp.floating):
                    yield a, b

    @staticmethod
    def match(a: Array, b: Array) -> Array:
        """Find the solution of A X = B.

        Args:
            a: Strict lower entries of A. Its diagonal is implicitly one.
            b: Columns of right-hand sides, with the same batch axes as A.

        Returns:
            The solution X with the shape of B.
        """
        return TriangularSystem._solve(a, b)


class SharedSolve(TriangularSystem):
    r"""Combine both tangent terms before solving for dX.

    The solution $X$ depends on both the lower triangular matrix $A$ and the
    right-hand sides $B$. A dot marks how a quantity changes when the inputs
    vary slightly. Only entries below the diagonal of $A$ can vary because
    the diagonal stays fixed at one.

    $$
    AX=B,\qquad A\dot X=\dot B-\dot A X.
    $$

    Solving separately for the effects of the two changes would repeat work with
    the same matrix. This FlexTape combines them first, then solves once for the
    change in $X$. In the backward pass, the gradients of both inputs can share
    one solve with the transpose of $A$. The forward pass still uses the original
    solver.

    References:
        [DeltaNet](https://arxiv.org/abs/2406.06484) introduces the triangular chunk system.
        ``GatedDeltaCore.delta_rule`` solves the gated version.
    """

    run = staticmethod(TriangularSystem._implicit(None))


class InverseSolve(TriangularSystem):
    r"""Use one inverse for both the solution and its derivative.

    The forward pass solves for $X$ using the lower triangular matrix $A$ and
    right-hand sides $B$. Computing how $X$ changes with either input uses the
    same matrix again. Dots below mark those changes.

    $$
    AM=I,\qquad X=MB,\qquad
    \dot X=M(\dot B-\dot A X).
    $$

    This FlexTape first solves against the identity matrix $I$ to obtain the
    inverse $M$. It then uses matrix multiplication for both the solution and its
    derivative. Many columns of $B$ can share the work of finding $M$. With few
    columns, forming and storing the whole inverse can cost more than solving
    directly. Rounding errors can grow when the system is sensitive to small input
    changes.

    References:
        [DeltaNet](https://arxiv.org/abs/2406.06484) introduces the triangular chunk system.
        ``GatedDeltaCore.delta_rule`` solves the gated version.
    """

    run = staticmethod(TriangularSystem._implicit(TriangularSystem._inverse))


class RightSolve(TriangularSystem):
    r"""Let the solver read the right-hand sides as rows.

    Each column of $B$ gives a system of equations with the same lower triangular
    matrix $A$. In the original equation, $A$ appears to the left of the
    unknown $X$. Transposing the equation puts those columns in rows and
    moves the coefficient matrix to the right.

    $$
    AX=B\quad\Longleftrightarrow\quad X^\top A^\top=B^\top.
    $$

    This FlexTape asks the solver to work with the transposed equation, then
    transposes the solution back. If the input already has the layout the solver
    needs, JAX can avoid a copy. Other layouts may require extra copies, and a
    different order of operations can change rounding.

    References:
        ``jax.lax.linalg.triangular_solve`` supports right-side solves and transposed
        coefficient matrices.
    """

    @staticmethod
    def run(a: Array, b: Array) -> Array:
        """Solve Xᵀ Aᵀ = Bᵀ and transpose the result.

        Args:
            a: Unit lower triangular system.
            b: Right-hand sides stored in columns.

        Returns:
            Solution columns in the original order.
        """
        return jax.lax.linalg.triangular_solve(
            a, b.mT, left_side=False, lower=True, unit_diagonal=True, transpose_a=True
        ).mT


class BlockSubstitution(TriangularSystem):
    r"""Solve two smaller systems in sequence.

    In a lower triangular system, the first equations depend only on the first
    unknowns. This FlexTape splits the coefficients into two triangular blocks $L$
    and $R$ and a block $C$ below $L$. It splits the rows of the right-hand sides
    into $B_1$ and $B_2$ and the solution into $U$ and $V$.

    $$
    \begin{bmatrix}L&0\\ C&R\end{bmatrix}
    \begin{bmatrix}U\\ V\end{bmatrix}=\begin{bmatrix}B_1\\ B_2\end{bmatrix},
    \qquad LU=B_1,\qquad RV=B_2-CU.
    $$

    Once the solver finds $U$, a matrix multiplication gives its contribution
    to the bottom equations. Subtracting that contribution leaves a smaller
    system for $V$. The matrix product can run in parallel across rows, but
    the second solve must wait for the first.

    References:
        [DeltaNet](https://arxiv.org/abs/2406.06484) introduces the triangular chunk system.
        ``GatedDeltaCore.delta_rule`` solves the gated version.
    """

    run = staticmethod(TriangularSystem._substitute)


class InverseBackward(TriangularSystem):
    r"""Use the inverse only when calculating the gradients.

    The forward pass uses the original solver to find $X$ from the lower
    triangular coefficients $A$ and right-hand sides $B$. During backpropagation,
    the loss gradient $G$ arriving at $X$ has one column per right-hand side. Bars
    below denote the gradients of the two inputs.

    $$
    AX=B,\qquad M=A^{-1},\qquad \bar B=M^\top G,\qquad
    \bar A=-\operatorname{tril}(\bar B X^\top,-1).
    $$

    The backward pass would normally solve with the transpose of $A$ for every
    column of $G$. This FlexTape forms the inverse $M$ once and uses its transpose
    in a matrix multiplication across all columns. It keeps only the gradient
    entries below the diagonal because the solver ignores the rest. The inverse
    needs extra storage and can amplify rounding errors. This custom backward pass
    does not support forward-mode differentiation.

    References:
        [DeltaNet](https://arxiv.org/abs/2406.06484) introduces the triangular chunk system.
        ``GatedDeltaCore.delta_rule`` solves the gated version.
    """

    run = staticmethod(TriangularSystem._reverse(TriangularSystem._solve, "inverse"))


class RightBackward(TriangularSystem):
    r"""Solve from the right only when calculating the gradients.

    The forward pass solves for $X$ with lower triangular coefficients $A$ and
    right-hand sides $B$. When the loss gradient $G$ arrives at $X$, the usual
    backward pass solves with the transpose of $A$ to find the gradient of $B$.
    Bars below denote input gradients.

    $$
    AX=B,\qquad \bar B^\top A=G^\top,\qquad
    \bar A=-\operatorname{tril}(\bar B X^\top,-1).
    $$

    This FlexTape transposes the gradient equation so the solver can read $G$ by
    rows and multiply by $A$ from the right. Depending on the layout, this can
    avoid a copy. The result also gives the gradient of $A$ below its diagonal,
    the only entries used by the solver. The forward calculation stays the same.
    This custom backward pass does not support forward-mode differentiation.

    References:
        ``jax.lax.linalg.triangular_solve`` supports right-side solves and transposed
        coefficient matrices.
    """

    run = staticmethod(TriangularSystem._reverse(TriangularSystem._solve, "right"))


class RecomputeSolution(TriangularSystem):
    r"""Recompute X during backpropagation instead of saving it.

    The lower triangular matrix $A$ and right-hand sides $B$ determine the
    solution $X$. The backward pass needs $X$ to turn the incoming loss gradient
    $G$ into the gradient of $A$. Bars denote the gradients of the inputs.

    $$
    X=A^{-1}B,\qquad A^\top\bar B=G,\qquad
    \bar A=-\operatorname{tril}(\bar B X^\top,-1).
    $$

    JAX can keep $X$ in memory until the backward pass. This FlexTape saves $A$
    and $B$ instead and runs the same solver again when it needs $X$. It never
    builds an inverse. If another operation already needs $B$, this can release
    $X$ earlier. Otherwise $B$ occupies as much space as $X$ and the extra solve
    may save no memory. This rule supports reverse-mode differentiation only.

    References:
        [DeltaNet](https://arxiv.org/abs/2406.06484) introduces the triangular chunk system.
        ``GatedDeltaCore.delta_rule`` solves the gated version.
    """

    run = staticmethod(TriangularSystem._reverse(TriangularSystem._solve, "recompute"))


class BlockBackward(TriangularSystem):
    r"""Use block substitution followed by a single transpose solve.

    This FlexTape splits the lower triangular matrix $A$ into two diagonal blocks
    $L$ and $R$ and a lower-left block $C$. The forward pass solves for the top
    rows $U$ of the solution $X$, then uses them to solve for the bottom rows $V$.
    The right-hand sides $B$ split into $B_1$ and $B_2$ in the same way. Bars mark
    loss gradients.

    $$
    LU=B_1,\qquad RV=B_2-CU,\qquad
    X=\begin{bmatrix}U\\V\end{bmatrix},\qquad A^\top\bar B=\bar X.
    $$

    Differentiating the two solves separately would also require passing gradients
    through the product that connects them. This FlexTape saves $A$ and $X$. The
    backward pass solves once with the transpose of the full matrix to find the
    gradient of $B$, then uses $X$ to compute the gradient below the diagonal of
    $A$. This rule supports reverse-mode differentiation only.

    References:
        [DeltaNet](https://arxiv.org/abs/2406.06484) introduces the triangular chunk system.
        ``GatedDeltaCore.delta_rule`` solves the gated version.
    """

    run = staticmethod(
        TriangularSystem._reverse(TriangularSystem._substitute, "transpose")
    )
