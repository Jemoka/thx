"""Change matrix layouts without changing which vocabulary entries contribute.

Each rule computes the same three products, Z = X Wᵀ, dX = dZ W and
dW = dZᵀ X. Operand order and accumulation precision can affect rounding.
"""

from typing import ClassVar
from jax import lax
import jax.numpy as jnp

from .unembed_projection import A, Pair, VocabularyProjection


class ReverseProjection(VocabularyProjection):
    r"""Compute W Xᵀ first, then transpose the scores into token order.

    The usual projection puts the token features $X$ on the left and produces
    one row of scores per token. This FlexTape puts the vocabulary weights $W$
    on the left, producing one row per class. Transposing the result gives the
    same score matrix $Z$.

    $$
    Z=XW^\top=(WX^\top)^\top .
    $$

    The two orders give XLA different ways to read the matrices. If XLA cannot
    write the scores directly in token order, the extra copy may outweigh any
    savings.

    References:
        theseus.model.unembed.fwd computes the original token-first product.
    """

    @classmethod
    def _project(cls, x: A, w: A) -> A:
        """Put the vocabulary matrix on the left."""
        return (w @ x.reshape(-1, x.shape[-1]).T).T.reshape(*x.shape[:-1], w.shape[0])


class ReverseGradients(VocabularyProjection):
    r"""Choose which backward products place score gradients on the right.

    The loss $\ell$ depends on token features $X$ and class weights $W$
    through the scores $XW^\top$. Both gradient products usually start with
    the score derivatives $G$. Transposing a product reverses the order of its
    inputs, so either product can put $G$ on the right.

    $$
    \nabla_X\ell=GW,\qquad \nabla_W\ell=G^\top X,\qquad
    AB=(B^\top A^\top)^\top .
    $$

    Each subclass chooses which products to reverse. This gives XLA a chance
    to read the shared score derivatives in a different order. XLA may already
    choose the same layout for both versions.

    References:
        theseus.model.unembed.fwd implements the original gradient products.
    """

    reverse_x: ClassVar[bool] = False
    reverse_w: ClassVar[bool] = False

    @classmethod
    def _gradients(cls, x: A, w: A, dz: A) -> Pair:
        """Compute the requested transposes and restore the input shapes."""
        dx = (
            (w.T @ dz.reshape(-1, w.shape[0]).T).T.reshape(x.shape)
            if cls.reverse_x
            else dz @ w
        )
        dw = (
            jnp.einsum("btd,btv->dv", x, dz).T
            if cls.reverse_w
            else jnp.einsum("btv,btd->vd", dz, x)
        )
        return dx, dw


class ReverseFeatures(ReverseGradients):
    r"""Compute Wᵀ dZᵀ for the token feature gradient.

    Each row of $G$ gives the derivatives of the loss $\ell$ with respect to
    one token's scores. The gradient of that token's features $X$ is a
    weighted sum of rows of the vocabulary weights $W$. This FlexTape computes
    the sum with the weights on the left.

    $$
    \nabla_X\ell=GW=(W^\top G^\top)^\top .
    $$

    The reversed product lets XLA read the weights in a different order. The
    result needs one row per token, so XLA may have to copy it. The weight
    gradient uses the usual product.

    References:
        theseus.model.unembed.fwd computes the original feature gradient.
    """

    reverse_x = True


class ReverseWeights(ReverseGradients):
    r"""Compute Xᵀ dZ for the vocabulary weight gradient.

    Every token contributes to the gradient of the vocabulary weights $W$.
    Each row of $X$ holds one token's features. The matching row of $G$ holds
    the derivatives of the loss $\ell$ with respect to its scores. This
    FlexTape sums the same contributions with the features on the left.

    $$
    \nabla_W\ell=G^\top X=(X^\top G)^\top .
    $$

    The product gives one row per feature. XLA can try a different layout for
    this multiplication, but copying the result back to one row per class may
    erase any benefit.

    References:
        theseus.model.unembed.fwd computes the original weight gradient.
    """

    reverse_w = True


class ReverseBoth(ReverseFeatures):
    r"""Transpose both gradient products.

    The backward pass reads the score derivatives $G$ twice, once for the
    gradient of the loss $\ell$ with respect to token features $X$ and once
    for the gradient with respect to vocabulary weights $W$. This FlexTape
    puts $G$ on the right in both products.

    $$
    \nabla_X\ell=(W^\top G^\top)^\top,\qquad
    \nabla_W\ell=(X^\top G)^\top .
    $$

    Changing both products lets XLA choose how to store the shared array $G$
    for both uses together. Restoring the original shapes of the two gradients
    can require extra copies.

    References:
        theseus.model.unembed.fwd computes both gradients with the score
        derivatives on the left.
    """

    reverse_w = True


class HighestPrecision(VocabularyProjection):
    r"""Request JAX's highest dot precision for all three products.

    A GPU may use less precision inside a matrix product than the output type
    suggests. This FlexTape asks JAX for its highest dot product precision
    when computing scores $Z$ from token features $X$ and vocabulary weights
    $W$. It makes the same request for both products involving the score
    derivatives $G$ of the loss $\ell$.

    $$
    Z=XW^\top,\qquad \nabla_X\ell=GW,\qquad \nabla_W\ell=G^\top X .
    $$

    This can reduce rounding errors while keeping the output types unchanged.
    Higher precision can cost time or have no effect if the device already
    uses it.

    References:
        [JAX matmul](https://docs.jax.dev/en/latest/_autosummary/jax.numpy.matmul.html)
        documents the precision setting for dot products.
    """

    precision = lax.Precision.HIGHEST


class WideFeatureGradient(VocabularyProjection):
    r"""Round the feature gradient only after its matrix product returns.

    For each token $t$ and feature $d$, the gradient of the loss $\ell$ sums
    contributions from every class $i$. Each contribution multiplies a score
    derivative $G_{ti}$ by a class weight $W_{id}$. The sum can lose precision
    if the product returns a low-precision result.

    $$
    (\nabla_X\ell)_{td}=
    \operatorname{cast}_{X}\!\left(\sum_i G_{ti}W_{id}\right).
    $$

    This FlexTape requests a result at least as wide as float32, then converts
    it to the type of the features $X$. This may require a larger temporary
    array. If the device already accumulates in float32, the final values may
    be identical.

    References:
        [JAX matmul](https://docs.jax.dev/en/latest/_autosummary/jax.numpy.matmul.html)
        documents how preferred_element_type controls the product's dtype.
    """

    @classmethod
    def _gradients(cls, x: A, w: A, dz: A) -> Pair:
        """Use at least float32 for the result of dZ W."""
        dx = jnp.matmul(dz, w, preferred_element_type=jnp.result_type(w, jnp.float32))
        return dx.astype(x.dtype), jnp.einsum("btv,btd->vd", dz, x)


class SplitVocabulary(VocabularyProjection):
    r"""Sum four partial feature gradients before rounding to the input dtype.

    The gradient of the loss $\ell$ with respect to token features $X$
    normally sums over the entire vocabulary in one product. This FlexTape
    divides the classes into four equal groups, padding with zeros as needed.
    Group $k$ pairs score derivatives $G_k$ with the matching rows of the
    weights $W_k$.

    $$
    \nabla_X\ell=\operatorname{cast}_{X}\!\left(
    \sum_{k=1}^4 G_k W_k\right).
    $$

    The four products can run independently. This FlexTape adds their results
    in at least float32 before converting to the feature type. Storing four
    partial gradients costs memory, and changing the order of addition can
    change rounding.

    References:
        [Vocabulary Parallelism at MLSys 2025](https://arxiv.org/abs/2411.05288)
        splits vocabulary work across devices. Here the split is local
        to a single gradient product.
    """

    @classmethod
    def _gradients(cls, x: A, w: A, dz: A) -> Pair:
        """Split the vocabulary into equal parts, adding zero rows if necessary."""
        pad = -w.shape[0] % 4
        groups = jnp.pad(dz, ((0, 0), (0, 0), (0, pad))).reshape(*x.shape[:-1], 4, -1)
        weights = jnp.pad(w, ((0, pad), (0, 0))).reshape(4, -1, x.shape[-1])
        partials = jnp.einsum(
            "btkv,kvd->kbtd",
            groups,
            weights,
            preferred_element_type=jnp.result_type(w, jnp.float32),
        )
        return partials.sum(0).astype(x.dtype), jnp.einsum("btv,btd->vd", dz, x)
