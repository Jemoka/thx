"""Choose the quarter of image patches visible to a masked autoencoder."""

import jax
import jax.numpy as jnp
from jax import Array

from theseus.model.flextape import FlexTape

from ..attention_order import Graph, Inputs, ScoreRows


class VisibleTop(ScoreRows):
    r"""Select only the visible quarter of a masked image.

    A masked image encoder gives each of $n$ patches a random score.
    The scores $s$ start in image order. Sorting them gives a list $p$
    of patch positions, but the encoder only needs the first $k$.

    $$
    k=\lfloor n/4\rfloor,\qquad p=\operatorname{argsort}(s)
    $$

    This FlexTape negates the scores. The $k$ largest values now identify
    the $k$ lowest original scores, so JAX can select the visible patches
    without ranking the rest.

    $$
    (p_i)_{0\le i<k}=\operatorname{indices}(\operatorname{top\_k}(-s,k))
    $$

    The rule treats positive and negative zero alike and places NaNs last.
    Patches with equal scores keep their original order.

    References:
        [MAE masking](https://github.com/facebookresearch/mae/blob/main/models_mae.py#L109-L125)
        sorts per-image scores and keeps a prefix.
    """

    NICE = 30

    @staticmethod
    def match(noise: Array) -> Array:
        """Sort the patches and keep the lowest quarter.

        Args:
            noise: One random score per patch.

        Returns:
            The visible patch indices.
        """
        return jnp.argsort(noise, axis=1)[:, : noise.shape[1] // 4]

    @staticmethod
    def run(noise: Array) -> Array:
        """Select the lowest quarter directly.

        Args:
            noise: One random score per patch.

        Returns:
            The visible patch indices.
        """
        keys = jnp.where(
            jnp.isnan(noise),
            -jnp.array(jnp.nan, noise.dtype),
            jnp.where(noise == 0, 0.0, -noise),
        )
        return jax.lax.top_k(keys, noise.shape[1] // 4)[1]


class UniquePatches(FlexTape):
    r"""Gather the visible patches without allowing duplicate destinations.

    The encoder picks the quarter of patches with the lowest random
    scores. The list $p$ gives their original positions. For each visible
    patch $i$, the encoder copies the corresponding row of features from
    $Y$ into row $i$ of $Z$.

    $$
    Z_i=Y_{p_i},\qquad i\ne j\implies p_i\ne p_j
    $$

    With arbitrary indices, two patches might send gradients to the
    same row of $Y$. Here sorting the scores lists each position once,
    even when scores tie. This FlexTape tells JAX that the positions
    are unique, so the backward pass can write each gradient directly
    to its original row.

    References:
        [MAE masking](https://github.com/facebookresearch/mae/blob/main/models_mae.py#L120-L125)
        gathers the first part of a patch permutation.
        [JAX gather](https://docs.jax.dev/en/latest/_autosummary/jax.lax.gather.html)
        explains the unique-indices guarantee.
    """

    NICE = 10

    @classmethod
    def match_inputs(cls, producers: Graph) -> Inputs:
        """Match patch rows with one score per patch.

        Args:
            producers: The JAX operations in the function.

        Yields:
            Patch features and a matrix of shuffle scores.
        """
        for y in ScoreRows.arrays(producers, 3):
            for (scores,) in VisibleTop.match_inputs(producers):
                if scores.shape == y.shape[:2]:
                    yield y, scores

    @staticmethod
    def match(y: Array, noise: Array) -> Array:
        """Gather the first quarter of the shuffled patches.

        Args:
            y: Patch features.
            noise: One random score per patch.

        Returns:
            Visible patch features in shuffled order.
        """
        return y[jnp.arange(y.shape[0])[:, None], VisibleTop.match(noise)]

    @staticmethod
    def run(y: Array, noise: Array) -> Array:
        """Tell JAX that a permutation cannot repeat patches.

        Args:
            y: Patch features.
            noise: One random score per patch.

        Returns:
            Visible patch features in shuffled order.
        """
        return y.at[jnp.arange(y.shape[0])[:, None], VisibleTop.match(noise)].get(
            unique_indices=True
        )


class GatherProjection(FlexTape):
    r"""Project only patches the encoder will keep.

    The encoder normally multiplies each image patch in $X$ by
    the shared weights $W$ and adds the corresponding position vector
    from $P$. It then keeps only the rows at the shuffled positions $I$,
    discarding three quarters of the work.

    $$
    (XW+P)_I=X_I W+P_I
    $$

    Each row depends only on its own patch and position. This FlexTape
    selects both before multiplying, so the GPU projects only the visible
    patches. The backward pass can add contributions to the weight and
    position gradients in a different order, which may change rounding.

    References:
        [MAE encoder](https://github.com/facebookresearch/mae/blob/main/models_mae.py#L134-L142)
        projects all patches and adds positions before masking.
    """

    @classmethod
    def match_inputs(cls, producers: Graph) -> Inputs:
        """Match patch projections with one position vector per projected row.

        Args:
            producers: The JAX operations in the function.

        Yields:
            Patches, projection weights, position vectors and shuffle scores.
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
            for (scores,) in VisibleTop.match_inputs(producers):
                if scores.shape == x.shape[:2]:
                    yield (
                        x,
                        w,
                        jax.core.ShapedArray((x.shape[1], w.shape[1]), x.dtype),
                        scores,
                    )

    @staticmethod
    def match(x: Array, w: Array, pos: Array, noise: Array) -> Array:
        """Project every patch before selecting visible ones.

        Args:
            x: Patch features.
            w: Projection weights.
            pos: Position vectors in image order.
            noise: One random score per patch.

        Returns:
            Projected visible patches with their position vectors.
        """
        return UniquePatches.match(x @ w + pos[None, :, :], noise)

    @staticmethod
    def run(x: Array, w: Array, pos: Array, noise: Array) -> Array:
        """Choose the visible patches before projecting them.

        Args:
            x: Patch features.
            w: Projection weights.
            pos: Position vectors in image order.
            noise: One random score per patch.

        Returns:
            Projected visible patches with their position vectors.
        """
        return UniquePatches.match(x, noise) @ w + pos[VisibleTop.match(noise)]
