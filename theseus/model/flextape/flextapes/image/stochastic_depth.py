"""Skip the dropped half of a stochastic-depth residual branch.

Both variants change the reduction order of weight gradients.
Only use them for finite activations when this rounding difference is acceptable.
"""

import jax
import jax.numpy as jnp
from jax import Array

from theseus.model.flextape import FlexTape

from ..attention_order import Graph, Inputs, ScoreRows


class ConditionalMLP(FlexTape):
    r"""Compute a residual branch only for the surviving samples.

    The model computes an update for every sample, then discards
    at least half the updates. The set $S$ identifies the samples with
    the lowest random scores. In a batch of $B$ samples, this set always
    has $\lfloor B/2\rfloor$ members.

    For sample $i$, the two weight matrices $W$ and $V$ transform
    the input $x_i$. The model doubles the update before adding it
    to the input to produce $y_i$.

    $$
    y_i=\begin{cases}
    x_i+2\,\operatorname{GELU}(x_i W)V & i\in S,\\
    x_i & i\notin S.
    \end{cases}
    $$

    This rule picks the samples first. Only those samples pass through
    the two matrix multiplications. JAX then adds each update back at
    its original position. This requires a fixed number of samples,
    which independent random decisions would not guarantee.

    The rule assumes finite inputs. Summing fewer terms in the
    backward pass can change how the weight gradients round.

    References:
        [DINOv2](https://github.com/facebookresearch/dinov2/blob/main/dinov2/layers/block.py#L160-L180)
        selects a subset before evaluating the residual branch.
        This rule keeps the input program's fixed half-batch selection.
    """

    @staticmethod
    def _residual(x: Array, w: Array, v: Array) -> Array:
        """Compute each sample’s scaled update through both projections."""
        return (jax.nn.gelu(x @ w) @ v) * 2.0

    @staticmethod
    def _survivors(noise: Array) -> Array:
        """Select the lowest scores, keeping the original order on ties."""
        return jnp.argsort(noise)[: noise.shape[0] // 2]

    @classmethod
    def match_inputs(cls, producers: Graph) -> Inputs:
        """Try each residual projection with one score per sample.

        Args:
            producers: The JAX operations in the function.

        Yields:
            Features, projection matrices and a vector of random scores.
        """
        for eq in producers.values():
            if eq.primitive is not jax.lax.dot_general_p:
                continue
            x, w = (v.aval for v in eq.invars[:2])
            if not isinstance(x, jax.core.ShapedArray) or not isinstance(
                w, jax.core.ShapedArray
            ):
                continue
            if x.ndim != 3 or w.ndim != 2 or x.shape[-1] != w.shape[0]:
                continue
            for noise in ScoreRows.arrays(producers, 1):
                if noise.shape == (x.shape[0],):
                    yield x, w, jax.core.ShapedArray(w.shape[::-1], w.dtype), noise

    @staticmethod
    def match(x: Array, w: Array, v: Array, noise: Array) -> Array:
        """Compute the residual before keeping half the samples.

        Args:
            x: Input features by sample, token and feature.
            w: First projection weights.
            v: Second projection weights.
            noise: Random scores that choose the surviving samples.

        Returns:
            Features with the residual added for surviving samples.
        """
        keep = jnp.argsort(jnp.argsort(noise)) < x.shape[0] // 2
        return x + jnp.where(
            keep[:, None, None], ConditionalMLP._residual(x, w, v), 0.0
        )

    @staticmethod
    def run(x: Array, w: Array, v: Array, noise: Array) -> Array:
        """Project only the surviving samples.

        Args:
            x: Input features by sample, token and feature.
            w: First projection weights.
            v: Second projection weights.
            noise: Random scores that choose the surviving samples.

        Returns:
            Features with the residual added for surviving samples.
        """
        ids = ConditionalMLP._survivors(noise)
        update = ConditionalMLP._residual(x[ids], w, v)
        return x.at[ids].add(update, unique_indices=True)


class SortedSurvivors(ConditionalMLP):
    r"""Project only survivors, keeping them in the original batch order.

    The model adds updates to the half of the batch with the lowest
    random scores. If it selects those samples before computing the
    updates, the samples arrive in score order. This rule sorts the
    selected indices once more to restore batch order.

    The list $p$ contains the indices of all $B$ samples in increasing
    score order. The list $I$ contains just the selected indices,
    sorted by their original positions.

    $$
    I=\operatorname{sort}\bigl((p_j)_{0\le j<\lfloor B/2\rfloor}\bigr)
    $$

    Only selected rows of $X$ pass through the weight matrices $W$
    and $V$. The output $Y$ keeps every other row unchanged.

    $$
    Y_I=X_I+2\,\operatorname{GELU}(X_I W)V,\qquad
    Y_i=X_i\quad(i\notin I)
    $$

    The rule tells JAX that the selected positions increase and never
    repeat. JAX can use that information both to read the inputs and
    to write the updates. Even in batch order, the shorter sums can
    change how weight gradients round. The rule assumes finite inputs
    and a fixed number of selected samples.

    References:
        [DINOv2](https://github.com/facebookresearch/dinov2/blob/main/dinov2/layers/block.py#L160-L180)
        evaluates a residual on a subset. Restoring batch order is
        an additional step here.
    """

    @staticmethod
    def run(x: Array, w: Array, v: Array, noise: Array) -> Array:
        """Restore sample order before the two projections.

        Args:
            x: Input features by sample, token and feature.
            w: First projection weights.
            v: Second projection weights.
            noise: Random scores that choose the surviving samples.

        Returns:
            Features with the residual added for surviving samples.
        """
        ids = jnp.sort(ConditionalMLP._survivors(noise))
        y = x.at[ids].get(indices_are_sorted=True, unique_indices=True)
        return x.at[ids].add(
            ConditionalMLP._residual(y, w, v),
            indices_are_sorted=True,
            unique_indices=True,
        )
