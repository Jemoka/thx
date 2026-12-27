"""Prune independent gated layers after all cross-token work has finished."""

from typing import ClassVar

import jax
import jax.numpy as jnp
from jax import Array

from theseus.model.flextape import FlexTape, slap
from .fusion_final import FinalRows
from .fusion_rows import ReplayRows
from .gated_shared import LearnedScale
from .gated_swiglu import ReplaySwiGLU
from .generation import Graph, Inputs
from .generation_experts import LastShared
from .generation_layers import TokenLayer
from .generation_rows import LastRow


class GatedRows(FinalRows):
    r"""Evaluate the last gated feed-forward layer on supervised rows.

    Tokens labeled $-1$ contribute nothing to the loss. After attention,
    the final feed-forward layer processes each token independently, so
    skipping those tokens cannot change a labeled token's features.

    Each row of $X$ contains one selected token. The first RMS normalization
    $N_1$ produces $H$. The matrices $G$ and $U$ produce gates and values.
    Each gate scales its matching value, shown by $\odot$. The matrix $D$
    maps the result back to the width of $X$ before the second RMS
    normalization $N_2$ produces $Y$.

    $$
    H=N_1(X),\qquad
    Y=N_2\!\left(X+\big(\operatorname{SiLU}(HG)\odot HU\big)D\right).
    $$

    This FlexTape selects rows before computing $H$, so omitted rows skip
    all three matrix products and the vocabulary projection. It fills spare
    rows with ignored tokens. If the smaller batch cannot hold every label,
    the rule processes all tokens. It runs on one device.

    References:
        ``theseus.model.layers.mlp.QwenMLP`` defines the gated update.
        ``theseus.model.block.qwen.QwenDecoderBlock`` adds it to the residual.
    """

    JOIN = False
    REPLAY = False

    @classmethod
    def match_inputs(cls, producers: Graph) -> Inputs:
        """Find a pair of input projections with the same output width.

        Args:
            producers: Operations that computed the model's values.

        Yields:
            Token input, normalization scales, gated layer weights and loss inputs.
        """
        for x, w, y in super().match_inputs(producers):
            for _, up in LastRow._matrices(producers, x):
                for scale in LastRow._vectors(producers, x):
                    yield x, scale, up, up, up.update(shape=up.shape[::-1]), scale, w, y

    @classmethod
    def _layer(cls, *args: Array, optimized: bool) -> Array:
        """Optionally join the two input products or rebuild the gate in reverse."""
        x, a, g, u, d, b = args
        h = TokenLayer.normalize(x, a)
        if optimized and cls.JOIN:
            gate, up = jnp.split(
                TokenLayer.project(h, jnp.concatenate((g, u), axis=1)), 2, -1
            )
        else:
            gate, up = TokenLayer.project(h, g), TokenLayer.project(h, u)
        act = (
            ReplaySwiGLU.run(gate, up)
            if optimized and cls.REPLAY
            else jax.nn.silu(gate) * up
        )
        return TokenLayer.normalize(x + TokenLayer.project(act, d), b)


class JoinedGatedRows(GatedRows):
    r"""Read the selected features once for both input projections.

    The final layer normally reads the same normalized features $H$ for
    two matrix products. Each selected token needs both the gate inputs
    $g$ and the values $u$. The activation $A$ scales each value by its
    corresponding gate.

    $$
    [g\mid u]=H[G\mid U]=[HG\mid HU],\qquad
    A=\operatorname{SiLU}(g)\odot u.
    $$

    This FlexTape places the columns of the gate weights $G$ beside those
    of the value weights $U$. One matrix product gives both results, which
    the layer splits into two halves. This can reduce reads of $H$, but
    joining the weights may require a copy.

    References:
        ``theseus.model.layers.mlp.QwenMLP`` computes these two projections separately.
    """

    JOIN = True


class ReplayGatedRows(GatedRows):
    r"""Recompute the selected tokens' SiLU gate in the backward pass.

    For each selected feature, the gate input $g$ controls how much of
    the value $u$ reaches the output $a$. The sigmoid $\sigma$ produces
    $s$. JAX can keep $s$, its slope and the gate value $gs$ until the
    backward pass.

    $$
    s=\sigma(g),\qquad a=g\,s\,u,\qquad
    \frac{\partial a}{\partial g}=u\big(s+g\,s(1-s)\big).
    $$

    This FlexTape saves just $g$ and $u$ for the activation. The backward
    pass evaluates the sigmoid again and computes its slope from $s$.
    This can release three arrays without repeating either projection.

    References:
        ``theseus.model.flextape.flextapes.gated_swiglu.ReplaySwiGLU``
        implements the reverse derivative.
    """

    REPLAY = True


class JoinedReplayRows(JoinedGatedRows):
    r"""Join the input projections and recompute the gate during training.

    Both projections read the same normalized token features $H$. This
    FlexTape puts the gate weights $G$ and value weights $U$ side by side
    so one matrix multiplication produces both $g$ and $u$.

    For each feature, the sigmoid $\sigma$ helps turn $g$ into the factor
    that scales $u$. The derivative of the output $a$ with respect to $u$
    needs that same factor.

    $$
    [g\mid u]=H[G\mid U],\qquad
    a=g\,\sigma(g)\,u,\qquad \frac{\partial a}{\partial u}=g\,\sigma(g).
    $$

    The backward pass rebuilds the factor from the saved gate input $g$
    and uses the saved value $u$ to differentiate the gate. This trades
    another sigmoid evaluation for fewer saved arrays. Joining the weights
    can reduce reads of $H$ but may require a temporary copy.

    References:
        ``fusion_experts.JoinedGatedRows`` joins the projections.
        ``gated_swiglu.ReplaySwiGLU`` rebuilds the gate.
    """

    REPLAY = True


class ReplayGatedHead(JoinedReplayRows):
    r"""Recompute both the gated activation and the selected probabilities.

    The final layer can keep both gate values and vocabulary probabilities
    until the backward pass. This FlexTape joins the two projections for
    the selected rows and saves their outputs $g$ and $u$. It also keeps
    the vocabulary scores $s$ for each token.

    The backward pass uses the sigmoid $\sigma$ to recover each gated
    feature $a$. It uses softmax to recover the probabilities needed for
    the gradient of each token's loss $\ell$ before averaging. The vector
    $e_y$ is one at the labeled class $y$ and zero elsewhere.

    $$
    a=g\,\sigma(g)\,u,\qquad
    \nabla_s\ell=\operatorname{softmax}(s)-e_y.
    $$

    The rule computes both gradients before leaving the calculation for
    the selected or full batch. This lets JAX release the intermediate
    arrays sooner. It repeats the exponentials and still needs the entire
    score matrix for that batch.

    References:
        ``gated_swiglu.ReplaySwiGLU`` and ``fusion_scores.ReplayScores``
        provide the two reverse derivatives.
    """

    STAGED = True
    _project = staticmethod(ReplayRows._project)


class SharedRows(FinalRows):
    r"""Keep every routing decision and shorten only the shared expert.

    A routed expert can accept only a limited number of tokens. Removing
    unlabeled tokens before routing could change which labeled tokens get
    a place. The shared expert $E$ processes each token independently.

    For one token, $x$ is the original feature row, $r$ is the routed
    update and $h$ is the shared expert's input. The learned vector $q$
    and sigmoid $\sigma$ produce a single weight $s$ for the entire shared
    update. RMS normalization gives the output $y$.

    $$
    s=\sigma(hq),\qquad
    y=\operatorname{RMSNorm}\!\left(x+\left(r+s\,E(h)\right)\right).
    $$

    This FlexTape selects matching rows of $x$, $r$ and $h$ after routing.
    Omitted tokens skip the shared expert and vocabulary projection. If
    the smaller batch cannot hold every label, the rule keeps all tokens.

    References:
        ``theseus.model.moe.shared.SharedGatedMoE`` combines the routed
        and shared expert outputs in this order.
    """

    NICE = -5
    STAGED = True
    TOKEN_INPUTS = 3
    INNER: ClassVar[tuple[type[FlexTape], ...]] = ()

    @classmethod
    def match_inputs(cls, producers: Graph) -> Inputs:
        """Look for a shared expert with a scalar gate per token.

        Args:
            producers: Operations that computed the model's values.

        Yields:
            Residual, routed update, shared input, parameters and loss inputs.
        """
        for x, w, y in super().match_inputs(producers):
            flat = x.update(shape=(y.size, x.shape[-1]))
            matrices = {m for _, m in LastRow._matrices(producers, flat)}
            gate = x.update(shape=(x.shape[-1], 1))
            if gate in matrices:
                for up in matrices:
                    for scale in LastRow._vectors(producers, x):
                        yield (
                            x,
                            x,
                            x,
                            up,
                            up,
                            up.update(shape=up.shape[::-1]),
                            gate,
                            scale,
                            w,
                            y,
                        )

    @classmethod
    def _layer(cls, *args: Array, optimized: bool) -> Array:
        """Leave the routed update intact while evaluating the selected shared rows."""
        x, routed, hidden, g, u, d, q, scale = args
        expert = (
            slap(LastShared.shared, default=False, tapes=list(cls.INNER))
            if optimized
            else LastShared.shared
        )
        return TokenLayer.normalize(x + (routed + expert(hidden, g, u, d, q)), scale)


class ReplaySharedGate(SharedRows):
    r"""Rebuild the shared expert's inner gate for the selected tokens.

    The shared expert has two gates. One scales each feature separately.
    The other scales the entire output row. For each selected feature,
    the first gate uses the sigmoid $\sigma$ of its input $g$ to scale
    the value $u$ and produce $a$.

    $$
    a=g\,\sigma(g)\,u,\qquad
    \sigma'(g)=\sigma(g)\big(1-\sigma(g)\big).
    $$

    JAX can keep the sigmoid and its slope until backpropagation. This
    FlexTape saves the projected inputs $g$ and $u$ and evaluates the
    sigmoid again when the backward pass needs those arrays. The gate
    for the entire row and all routing decisions stay unchanged.

    References:
        ``gated_swiglu.ReplaySwiGLU`` implements the inner gate derivative.
        ``theseus.model.moe.shared.SharedGatedMoE`` defines the outer gate.
    """

    INNER = (ReplaySwiGLU,)


class ReplaySharedScale(SharedRows):
    r"""Save one learned sigmoid value per selected shared-expert row.

    A single score $z$ controls how much of a token's shared expert output
    $h$ reaches the scaled row $y$. Because every feature uses the same
    sigmoid weight $s$, the gradient $\bar z$ combines contributions from
    every feature $i$ of the incoming gradient $\bar y$.

    $$
    s=\sigma(z),\qquad y=s\,h,\qquad
    \bar z=s(1-s)\sum_i \bar y_i h_i.
    $$

    JAX can keep both $s$ and its slope until the backward pass. This
    FlexTape keeps $s$ in float32 and converts it to the feature type when
    scaling $h$. The backward pass computes the slope from $s$, saving
    one scalar per selected row. The routed experts still process the
    original batch.

    References:
        ``theseus.model.flextape.flextapes.gated_shared.LearnedScale``
        implements this reverse derivative.
    """

    INNER = (LearnedScale,)


class ReplaySharedBoth(SharedRows):
    r"""Recover both sigmoid derivatives in the selected shared expert.

    The shared expert computes one sigmoid $p$ per feature from the gate
    input $g$. A second sigmoid $s$ uses a single score $z$ to scale the
    whole output row. JAX can save the slopes of both sigmoids for the
    backward pass.

    $$
    p=\sigma(g),\qquad s=\sigma(z),\qquad
    \frac{dp}{dg}=p(1-p),\qquad\frac{ds}{dz}=s(1-s).
    $$

    This FlexTape saves the feature inputs and one float32 weight $s$ per
    selected row. The backward pass evaluates the inner sigmoid again
    to recover $p$ and reads $s$ directly. It can then compute both slopes
    without keeping either array of slopes. Routing still uses all tokens.

    References:
        ``gated_swiglu.ReplaySwiGLU`` recomputes the inner gate.
        ``gated_shared.LearnedScale`` saves the outer gate.
    """

    INNER = (ReplaySwiGLU, LearnedScale)
