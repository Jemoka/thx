"""Invert the two diagonal blocks of a unit lower triangular system together."""

import jax.numpy as jnp
from jax import Array
from .qwen_solve import TriangularSystem


class DiagonalSolves(TriangularSystem):
    r"""Apply diagonal inverses separately without forming the full inverse.

    In a lower triangular system, the top rows can be solved independently of the bottom
    rows. This FlexTape splits the matrix into diagonal blocks $L$ and $R$ with $C$ below
    $L$. It splits the right-hand sides into matching rows $B_1$ and $B_2$.

    $$
    M=L^{-1},\qquad N=R^{-1},\qquad
    U=MB_1,\qquad V=N(B_2-CU).
    $$

    The two diagonal blocks can be inverted together. Once the top solution $U$ is known,
    the bottom rows need only subtract $CU$ and apply $N$ to get $V$. This avoids building
    the full inverse. An odd row count leaves unequal halves, so the original solve runs
    unchanged.

    References:
        [DeltaNet](https://arxiv.org/abs/2406.06484) introduces the triangular chunk system.
        ``GatedDeltaCore.delta_rule`` solves the gated version.
    """

    @staticmethod
    def _diagonal(a: Array) -> tuple[Array, Array, Array]:
        """Stack equal diagonal blocks so the solver handles both in one batch."""
        n = a.shape[-1] // 2
        diag = TriangularSystem._inverse(jnp.stack((a[..., :n, :n], a[..., n:, n:])))
        return diag[0], a[..., n:, :n], diag[1]

    @staticmethod
    def run(a: Array, b: Array) -> Array:
        """Solve the top rows before correcting the bottom right-hand sides.

        Args:
            a: Unit lower triangular system.
            b: Right-hand sides stored in columns.

        Returns:
            The solution of A X = B.
        """
        if a.shape[-1] % 2:
            return TriangularSystem._solve(a, b)
        left, cross, right = DiagonalSolves._diagonal(a)
        high, low = jnp.split(b, 2, axis=-2)
        x = TriangularSystem._multiply(left, high)
        return jnp.concatenate(
            (
                x,
                TriangularSystem._multiply(
                    right, low - TriangularSystem._multiply(cross, x)
                ),
            ),
            axis=-2,
        )


class BlockInverse(TriangularSystem):
    r"""Assemble both diagonal inverses and the lower-left block before applying them.

    The bottom rows of a lower triangular system depend on the top rows through the block
    $C$. The two diagonal blocks $L$ and $R$ can be inverted independently. Their inverses
    also determine how the top rows affect the bottom solution.

    $$
    A=\begin{bmatrix}L&0\\C&R\end{bmatrix},\qquad
    A^{-1}=\begin{bmatrix}L^{-1}&0\\-R^{-1}CL^{-1}&R^{-1}\end{bmatrix}.
    $$

    This FlexTape inverts equal halves in one batch and computes the lower-left block
    once. The forward and backward passes can then use the full inverse for every column.
    Keeping it costs memory. For odd sizes the rule computes the inverse in one piece.

    References:
        [DeltaNet](https://arxiv.org/abs/2406.06484) introduces the triangular chunk system.
        ``GatedDeltaCore.delta_rule`` solves the gated version.
    """

    @staticmethod
    def _assemble(left: Array, cross: Array, right: Array) -> Array:
        """Recover the lower-left block of the inverse from both diagonal inverses."""
        lower = -TriangularSystem._multiply(
            right, TriangularSystem._multiply(cross, left)
        )
        upper = jnp.concatenate((left, jnp.zeros_like(lower.mT)), axis=-1)
        return jnp.concatenate(
            (upper, jnp.concatenate((lower, right), axis=-1)), axis=-2
        )

    @staticmethod
    def _block_inverse(a: Array) -> Array:
        """Use an ordinary solve if the halves cannot share a batch."""
        return (
            TriangularSystem._inverse(a)
            if a.shape[-1] % 2
            else BlockInverse._assemble(*DiagonalSolves._diagonal(a))
        )

    run = staticmethod(TriangularSystem._implicit(_block_inverse))


class FiniteInverse(TriangularSystem):
    r"""Use matrix products instead of triangular solves inside small diagonal blocks.

    Each diagonal block has the form $I+L$, where $I$ is the identity and $L$ has entries
    only below the diagonal. Each successive power of $L$ gains another diagonal of zeros.
    With $n$ rows, the power $L^n$ vanishes, so the inverse needs only finitely many
    terms.

    $$
    L^n=0,\qquad (I+L)^{-1}=\sum_{j=0}^{n-1}(-L)^j.
    $$

    This FlexTape splits the system until each block has at most eight rows. Repeated
    squaring doubles the number of terms covered at each step, giving the complete sum
    using matrix products. Combining the blocks requires extra products and can change
    rounding.

    References:
        [When Good Enough Is Optimal](https://arxiv.org/abs/2606.06034) explores truncated
        series for quantized Gated DeltaNet. Here each small block uses the complete finite
        series.
    """

    @staticmethod
    def _finite_inverse(a: Array) -> Array:
        """Sum the finite series I − L + L² − … for A = I + L."""
        n = a.shape[-1]
        if n > 8:
            mid = n // 2
            left, right = a[..., :mid, :mid], a[..., mid:, mid:]
            if n % 2:
                return BlockInverse._assemble(
                    FiniteInverse._finite_inverse(left),
                    a[..., mid:, :mid],
                    FiniteInverse._finite_inverse(right),
                )
            diag = FiniteInverse._finite_inverse(jnp.stack((left, right)))
            return BlockInverse._assemble(diag[0], a[..., mid:, :mid], diag[1])
        # L**n vanishes. Repeated squaring doubles the terms at each step.
        power = -jnp.tril(a, -1)
        result = jnp.eye(n, dtype=a.dtype) + power
        for _ in range(1, (n - 1).bit_length()):
            power = TriangularSystem._multiply(power, power)
            result = result + TriangularSystem._multiply(power, result)
        return result

    run = staticmethod(TriangularSystem._implicit(_finite_inverse))
