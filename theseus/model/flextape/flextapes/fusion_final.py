"""Move the selection of labeled tokens before the final feed-forward layer."""

from abc import abstractmethod

import jax.numpy as jnp
from jax import Array, lax

from theseus.model.loss import cross_entropy
from .fusion_rows import SparseLoss, SelectedRows, ReplayRows
from .generation import Graph, Inputs
from .generation_layers import TokenLayer
from .generation_rows import LastRow


class FinalRows(SparseLoss):
    r"""Select tokens before a layer that processes each token independently.

    A training batch can include prompt tokens that help predict the answer
    but have no loss of their own. Once the model has finished mixing
    information between tokens, the last feed-forward layer $f$ processes
    each row of features $X$ on its own. The result for positions $I$ is
    the same whether the model selects them before or after that layer.

    $$
    f(X)_I=f(X_I).
    $$

    This FlexTape selects every labeled position and applies the same
    selection to each input, including the features added back at the end.
    The weights stay unchanged. The smaller products can change rounding
    and only save work if no other output needs the omitted rows. Moving
    the selection earlier than attention or routing could change the result.

    References:
        [BERT](https://github.com/google-research/bert/blob/master/run_pretraining.py#L220-L243)
        selects positions before a per-token prediction layer. Here the
        selection extends through the model's final feed-forward layer.
    """

    NICE = -3
    TOKEN_INPUTS = 1
    RESTORE = False
    _project = staticmethod(SelectedRows._project)

    @classmethod
    @abstractmethod
    def _layer(cls, *args: Array, optimized: bool) -> Array:
        """Apply the independent token updates and the final normalization."""

    @classmethod
    def match(cls, *args: Array) -> Array:
        """Find a final feed-forward layer followed by a vocabulary loss.

        Args:
            *args: Token inputs, layer parameters, vocabulary weights and labels.

        Returns:
            The mean cross-entropy over all labels except -1.
        """
        hidden = cls._layer(*args[:-2], optimized=False)
        return cross_entropy(hidden @ args[-2].T, args[-1])

    @classmethod
    def run(cls, *args: Array) -> Array:
        """Use the shorter matrix only when it includes every labeled position.

        Args:
            *args: Token inputs, layer parameters, vocabulary weights and labels.

        Returns:
            The mean loss over labeled tokens. If even one label would
            be lost, the layer processes every position in the batch.
        """
        y = args[-1]
        limit = cls._capacity(y)
        fits = (y != -1).sum() <= limit

        def selected(*values: Array) -> tuple[Array, Array]:
            """Align each token input with the selected labels before the last layer."""
            labels = values[-1]
            index = cls._positions(labels != -1, limit)
            inputs = (
                cls._take(t, index, labels.ndim) for t in values[: cls.TOKEN_INPUTS]
            )
            hidden = cls._layer(*inputs, *values[cls.TOKEN_INPUTS : -2], optimized=True)
            if cls.RESTORE:
                empty = jnp.zeros_like(values[0]).reshape(-1, hidden.shape[-1])
                restored = empty.at[index].set(
                    hidden[0], indices_are_sorted=True, unique_indices=True
                )
                return restored.reshape(values[0].shape), labels
            return hidden, cls._take(labels, index, labels.ndim)

        def full(*values: Array) -> Array:
            """Keep all token rows when the batch contains too many labels."""
            return cls._layer(*values[:-2], optimized=True)

        if cls.RESTORE and not cls.STAGED:
            hidden = lax.cond(fits, lambda *v: selected(*v)[0], full, *args)
            return cls._project(hidden, args[-2], y)

        def compact(*values: Array) -> Array:
            """Score the features and labels selected together."""
            h, t = selected(*values)
            return cls._project(h, values[-2], t)

        return cls._branch(
            fits, compact, lambda *v: cls._project(full(*v), v[-2], v[-1]), args
        )


class GPTRows(FinalRows):
    r"""Skip ignored rows in GPT's last MLP and vocabulary projection.

    GPT usually runs its last feed-forward network, or MLP, on every
    token. This FlexTape selects the rows $X$ needed for the loss before
    the first of two LayerNorm operations $N_1$ and $N_2$. The MLP uses
    weights $U,D$ and biases $a,b$. GPT adds the input features back
    before the second LayerNorm produces the final features $H$.

    $$
    H=N_2\!\left(X+\operatorname{GELU}(N_1(X)U+a)D+b\right),
    \qquad S=HW^\top.
    $$

    Each token's features depend only on its own input row here.
    Discarded rows therefore skip both normalizations and both MLP
    products. The rule multiplies $H$ by the vocabulary weights $W$ in
    chunks so only part of the score matrix $S$ needs to be in memory
    at once. The loss still averages over every labeled token.

    References:
        ``theseus.model.layers.mlp.MLP`` defines the two biased projections and GELU.
        ``theseus.model.unembed.unembed`` computes the chunked classifier loss.
    """

    @classmethod
    def match_inputs(cls, producers: Graph) -> Inputs:
        """Infer the MLP width and bias sizes from the actual projections.

        Args:
            producers: Operations that computed the model's values.

        Yields:
            Token features, normalization and MLP parameters, weights and labels.
        """
        for x, w, y in super().match_inputs(producers):
            scale = x.update(shape=(x.shape[-1],))
            for _, up in LastRow._matrices(producers, x):
                bias = up.update(shape=(up.shape[1],))
                down = up.update(shape=up.shape[::-1])
                yield x, scale, scale, up, bias, down, scale, scale, scale, w, y

    @classmethod
    def _layer(cls, *args: Array, optimized: bool) -> Array:
        """Preserve both affine normalizations and biases around the GELU update."""
        x, a, b, up, c, down, d, scale, bias = args
        update = TokenLayer.mlp(TokenLayer.norm(x, a, b), up, c, down, d)
        return TokenLayer.norm(x + update, scale, bias)


class EarlyGPTRows(GPTRows):
    r"""Differentiate the selected GPT rows inside the projection branch.

    During training, JAX can hold the last feed-forward layer's intermediate
    values until the backward pass. This FlexTape computes the gradients
    while it still has the features $H$ and vocabulary weights $W$ used
    to produce the scores $S$. Here $G$ measures how the scalar loss $L$
    changes with each score.

    $$
    S=HW^\top,\qquad G=\nabla_S L,\qquad
    \nabla_H L=GW,\qquad \nabla_W L=G^\top H.
    $$

    Whether the labels fit in the smaller matrix or require the full batch,
    the rule also differentiates the feed-forward layer before returning
    the loss. JAX can then release the intermediate values. The backward
    pass scales the saved gradients by the caller's loss multiplier.
    Scaling after the products can change rounding.

    References:
        ``fusion_rows.EarlyRows`` applies early differentiation to the projection.
        This rule includes the last MLP in that calculation.
    """

    STAGED = True


class GPTOnly(GPTRows):
    r"""Skip ignored rows only in the last GPT feed-forward layer.

    GPT can skip the last feed-forward layer for an ignored token while
    keeping the vocabulary projection the same size. This FlexTape applies
    the layer and final normalization $f$ to the features $x_i$ at selected
    positions $I$. These include every labeled token and any rows needed
    to fill the smaller matrix.

    $$
    H_i=\begin{cases}
    f(x_i)&i\in I,\\
    0&i\notin I.
    \end{cases}
    \qquad S=HW^\top.
    $$

    The rule writes each result back to its original position in $H$
    and leaves the other rows at zero. Multiplying by vocabulary weights
    $W$ still produces scores $S$ for every token. The loss ignores the
    omitted rows. This saves feed-forward work but adds a write into a
    full-sized matrix.

    References:
        ``fusion_final.GPTRows`` defines the selected feed-forward calculation.
        ``theseus.model.loss.cross_entropy`` ignores the omitted positions.
    """

    RESTORE = True


class EarlyGPTOnly(GPTOnly):
    r"""Compute the short MLP gradient and full vocabulary gradient together.

    The last feed-forward network, or MLP, processes only the selected
    positions $I$. This FlexTape writes its final features into a full
    matrix $H$ with zeros elsewhere. The vocabulary weights $W$ still
    produce scores $S$ for every token. Let $G$ be the gradient of the
    loss $L$ with respect to those scores.

    $$
    S=HW^\top,\qquad G=\nabla_S L,\qquad
    \nabla_W L=G^\top H,\qquad (\nabla_H L)_I=(GW)_I.
    $$

    The weight gradient uses the full matrix. Only the rows in $I$ pass
    gradients back through the MLP. The rule computes both gradients
    before returning the loss, so JAX can release $H$ without waiting
    for the backward pass. This saves MLP work, but the vocabulary
    projection still processes the full batch.

    References:
        ``fusion_final.GPTOnly`` restores the full row layout.
        ``fusion_rows.EarlyRows`` supplies the gradient schedule.
    """

    STAGED = True


class ReplayGPTRows(GPTRows):
    r"""Rebuild class probabilities after pruning the last GPT layer.

    GPT's last feed-forward layer and final normalization produce features
    $h_i$ for each selected token $i$. A product with vocabulary weights
    $W$ gives the scores $s_i$. To differentiate the token loss $\ell_i$,
    the model needs the class probabilities and a vector $e_{y_i}$ with
    a one at the correct class $y_i$ and zeros elsewhere.

    $$
    s_i=h_iW^\top,\qquad
    \nabla_{s_i}\ell_i=\operatorname{softmax}(s_i)-e_{y_i}.
    $$

    This FlexTape keeps the scores in their original precision. The
    backward pass recomputes the exponentials to recover the probabilities.
    That avoids saving float32 exponentials between passes, but the entire
    selected score matrix must fit in memory at once. A projection in
    chunks can use less memory for large batches.

    References:
        ``fusion_scores.ReplayScores`` reconstructs probabilities from saved scores.
    """

    _project = staticmethod(ReplayRows._project)


class EarlyReplayGPTRows(ReplayGPTRows):
    r"""Rebuild probabilities and finish GPT gradients in the chosen branch.

    The backward pass needs class probabilities for each labeled token
    $i$. This FlexTape rebuilds them from the scores $s_i$ while computing
    the mean loss $L$ and its gradients. Here $n$ counts the labels and
    $e_{y_i}$ has a one at the target class $y_i$ and zeros elsewhere.

    $$
    \nabla_{s_i} L=\frac{\operatorname{softmax}(s_i)-e_{y_i}}{\max(1,n)},
    \qquad \bar\theta=g\,\nabla_\theta L.
    $$

    The rule finishes differentiating the feed-forward and vocabulary
    weights $\theta$ before returning the loss. JAX can release the scores
    at that point. When the backward pass receives the loss multiplier $g$,
    it scales the saved gradients to obtain $\bar\theta$. This can reduce
    memory use between passes, but repeats the exponentials and can
    change rounding at low precision.

    References:
        ``fusion_final.ReplayGPTRows`` rebuilds probabilities on selected rows.
        ``fusion_rows.EarlyRows`` supplies the gradient schedule.
    """

    STAGED = True
