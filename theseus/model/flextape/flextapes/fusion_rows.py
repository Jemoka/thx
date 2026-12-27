"""Predict labels for selected tokens without changing which labels count."""

from collections.abc import Callable, Iterable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.extend import core

from theseus.model.flextape import FlexTape
from theseus.model.loss import cross_entropy
from theseus.model.unembed import unembed

from .fusion_scores import ReplayScores
from .unembed import ChunkedUnembed


class SparseLoss(FlexTape):
    r"""Choose between a smaller projection and the original batch.

    A training example can include a long prompt even when only the answer
    counts toward the loss. Scoring every prompt token against the whole
    vocabulary wastes work. These rules use a shorter matrix when all the
    labels fit in it.

    JAX needs to know the matrix size before it sees the labels. For $N$
    tokens, the rule starts with a budget $H$ of roughly half the rows.
    It rounds down to a multiple of $b$, the largest of 1, 512 and 4,096
    that fits in $H$. The result $K$ must cover every labeled position in $I$.

    $$
    H=\max(1,\lfloor N/2\rfloor),\qquad
    K=b\lfloor H/b\rfloor,\qquad
    \text{use the smaller projection if } |I|\le K.
    $$

    The ordered selection fills spare rows with distinct ignored tokens.
    This lets the backward pass write each gradient to a different row.
    If any label would be lost, the rule scores the full batch. These rules
    skip multi-device runs because moving rows between devices can be costly.

    References:
        [TRL SFTTrainer](https://huggingface.co/docs/trl/v1.7.1/en/sft_trainer)
        selects non-ignored tokens before projection in ``chunked_nll``.
        This rule adds a fixed capacity and a full-batch fallback.
    """

    NICE = -2
    STAGED = False

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Find vocabulary projections and arrays with one possible label per token.

        Args:
            producers: Operations that produced each value.

        Yields:
            Features, weights and integer labels with matching token axes.
        """
        if jax.sharding.get_abstract_mesh().size > 1:
            return
        for x, w, y in ChunkedUnembed.match_inputs(producers):
            if y.size and y.ndim:
                yield x, w, y

    @staticmethod
    def _capacity(labels: Array) -> int:
        """Choose a fixed number of token rows for the smaller projection."""
        half = max(1, labels.size // 2)
        tile = 4096 if half >= 4096 else 512 if half >= 512 else 1
        return half // tile * tile

    @staticmethod
    def _positions(active: Array, size: int) -> Array:
        """Keep labeled tokens and enough distinct ignored tokens to fill the matrix."""
        active = active.ravel()
        extra = jnp.cumsum(~active) <= size - active.sum()
        return jnp.nonzero(active | extra, size=size)[0]

    @staticmethod
    def _take(values: Array, index: Array, rank: int) -> Array:
        """Flatten the token axes and read the selected positions in order."""
        flat = values.reshape(-1, *values.shape[rank:])
        return jnp.take(
            flat,
            index,
            axis=0,
            mode="clip",
            indices_are_sorted=True,
            unique_indices=True,
        )[None]

    @classmethod
    def _branch(
        cls,
        fits: Array,
        small: Callable[..., Array],
        full: Callable[..., Array],
        args: tuple[Array, ...],
    ) -> Array:
        """Optionally compute gradients before leaving the branch that produced the loss."""
        if not cls.STAGED:
            value: Array = lax.cond(fits, small, full, *args)
            return value
        positions = tuple(
            i for i, x in enumerate(args) if jnp.issubdtype(x.dtype, jnp.floating)
        )

        @jax.custom_vjp
        def evaluate(flag: Array, *inputs: Array) -> Array:
            """Use the original calculation whenever even one label would be lost."""
            value: Array = lax.cond(flag, small, full, *inputs)
            return value

        def forward(flag: Array, *inputs: Array) -> Any:
            """Save the loss derivatives from the branch that actually ran."""
            return lax.cond(
                flag,
                jax.value_and_grad(small, positions),
                jax.value_and_grad(full, positions),
                *inputs,
            )

        def backward(grads: tuple[Array, ...], scale: Array) -> Any:
            """Scale each saved gradient by the weight the caller gives the loss."""
            result: list[Array | None] = [None] * (len(args) + 1)
            for i, g in zip(positions, grads, strict=True):
                result[i + 1] = g * scale.astype(g.dtype)
            return tuple(result)

        evaluate.defvjp(forward, backward)
        result: Array = evaluate(fits, *args)
        return result


class SelectedRows(SparseLoss):
    r"""Project the labeled tokens in chunks, in their original order.

    The usual loss computes scores for every token, then ignores positions
    with label $-1$. Only positions in the remaining set $I$ affect the mean
    loss $L$. For token $i$, the model multiplies its features $x_i$ by the
    vocabulary weights $W$ to get a score $s_{ij}$ for each class $j$.
    The label $y_i$ identifies the correct class.

    $$
    s_i=x_i W^\top,\qquad
    L=\frac{\sum_{i\in I}\left(\log\sum_j e^{s_{ij}}-s_{i,y_i}\right)}
            {\max(1,|I|)}.
    $$

    This FlexTape selects features and labels together before computing
    scores. When all labels fit, it processes the shorter matrix in chunks
    so only a few rows of scores need to be in memory at once. Ignored
    rows used to fill the matrix leave the mean unchanged. Smaller matrix
    products and a different order of addition can change rounding.

    References:
        [TRL SFTTrainer](https://huggingface.co/docs/trl/v1.7.1/en/sft_trainer)
        describes selecting labels and chunking the loss in ``chunked_nll``.
        ``theseus.model.unembed.unembed`` computes the chunked projection.
    """

    @staticmethod
    def match(x: Array, w: Array, y: Array) -> Array:
        """Find a projection followed directly by cross-entropy.

        Args:
            x: Token features.
            w: Vocabulary weights with one row per class.
            y: One label per token. A label of -1 means ignore.

        Returns:
            Mean cross-entropy of the labeled tokens.
        """
        return cross_entropy(x @ w.T, y)

    @staticmethod
    def _project(x: Array, w: Array, y: Array) -> Array:
        """Limit the number of token scores held in memory at once."""
        loss = unembed(x, w, y)[1]
        assert loss is not None
        return loss

    @staticmethod
    def _fits(y: Array, limit: int) -> Array:
        """Check whether all labeled tokens fit in the smaller projection."""
        return (y != -1).sum() <= limit

    @classmethod
    def _pack(cls, x: Array, y: Array, limit: int) -> tuple[Array, Array]:
        """Keep the same token positions in the features and labels."""
        idx = cls._positions(y != -1, limit)
        return cls._take(x, idx, y.ndim), cls._take(y, idx, y.ndim)

    @classmethod
    def run(cls, x: Array, w: Array, y: Array) -> Array:
        """Use the smaller projection only if every label fits.

        Args:
            x: Token features.
            w: Vocabulary weights.
            y: Token labels, or -1 for ignored positions.

        Returns:
            Mean loss, or zero if there are no labels.
        """
        limit = cls._capacity(y)

        def compact(h: Array, table: Array, labels: Array) -> Array:
            """Project the selected rows with their corresponding labels."""
            features, targets = cls._pack(h, labels, limit)
            return cls._project(features, table, targets)

        return cls._branch(cls._fits(y, limit), compact, cls._project, (x, w, y))


class EarlyRows(SelectedRows):
    r"""Differentiate the chosen projection before leaving the branch.

    The forward pass chooses whether to score a shorter matrix or the
    full batch. JAX can keep intermediate values from that choice until
    the backward pass needs them. This FlexTape computes the gradients
    of the scalar loss $L$ with respect to the features $X$ and vocabulary
    weights $W$ as soon as it computes the loss.

    $$
    (G_X,G_W)=(\nabla_X L,\nabla_W L),\qquad
    (\bar X,\bar W)=(aG_X,aG_W).
    $$

    The forward pass saves $G_X$ and $G_W$, so it can release the scores.
    When the backward pass receives the loss multiplier $a$, it scales those
    saved gradients to produce $\bar X$ and $\bar W$. Applying the multiplier
    after the matrix products can change rounding.

    References:
        [Liger Kernel](https://arxiv.org/abs/2410.10989) describes fused
        projection and loss. Its
        [scalar loss](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/fused_linear_cross_entropy.py#L455-L461)
        also computes gradients during the forward pass.
    """

    STAGED = True


class OrderedRows(SelectedRows):
    r"""Use one matrix product for all selected tokens.

    The model normally scores every token against the vocabulary.
    This FlexTape builds an ordered list $J$ of labeled positions and
    enough ignored positions to fill a smaller matrix. It uses $J$ to
    keep each feature row in $X$ paired with its label in $y$.

    $$
    L=\operatorname{CrossEntropy}(X_J W^\top,y_J).
    $$

    One multiplication with vocabulary weights $W$ scores all selected rows.
    This avoids a loop over chunks, but all selected scores can occupy memory
    at once. Labels equal to $-1$ contribute nothing to the mean loss $L$.
    If the list cannot hold all labels, the rule uses the full batch.

    References:
        ``theseus.model.loss.cross_entropy`` defines the mean over labeled tokens.
    """

    _project = staticmethod(SelectedRows.match)


class ReplayRows(SelectedRows):
    r"""Rebuild probabilities when differentiating the selected rows.

    After selecting the labeled tokens, JAX can keep one float32 value
    per class until the backward pass. For scores $s$ and label $y$,
    the gradient of the token loss $\ell$ needs the probabilities $p$ and
    a vector $e_y$ that has a one at $y$ and zeros everywhere else.

    $$
    p=\operatorname{softmax}(s),\qquad
    \ell=-\log p_y,\qquad \nabla_s\ell=p-e_y.
    $$

    This FlexTape saves the scores in their original precision, along with
    the maximum and a sum for each row. The backward pass recomputes the
    exponentials to recover $p$. This costs extra arithmetic but reduces
    the memory needed between passes when the scores use fewer than 32 bits.

    References:
        ``theseus.model.flextape.flextapes.fusion_scores.ReplayScores``
        provides the selected log probability and its reverse derivative.
    """

    @staticmethod
    def _project(x: Array, w: Array, y: Array) -> Array:
        """Return the mean negative log probability of the labeled tokens."""
        selected = ReplayScores.run(x @ w.T, y)[..., 0]
        valid = y != -1
        return -jnp.where(valid, selected, 0).sum() / jnp.maximum(1, valid.sum())


class SequenceRows(OrderedRows):
    r"""Give each sequence its own fixed number of prediction slots.

    Building one list of labeled positions for the batch can require a
    running count across sequence boundaries. This FlexTape finds the
    labeled positions $I_b$ in each sequence $b$ independently. Each
    sequence has length $T$ and gets room for $K$ predictions.

    $$
    K=\max(1,\lfloor T/2\rfloor),\qquad
    \max_b |I_b|\le K.
    $$

    The smaller projection runs only if every sequence fits. For example,
    an eight-token sequence with five labels forces the entire batch to use
    the full projection, even if another sequence has no labels. The loss
    still averages over all labeled tokens together.

    References:
        [BERT](https://github.com/google-research/bert/blob/master/run_pretraining.py#L220-L243)
        gathers prediction positions per sequence before scoring them.
        This rule derives the positions from the labels.
    """

    @classmethod
    def select(cls, x: Array, y: Array) -> tuple[Array, Array, Array]:
        """Gather labeled tokens independently within each sequence.

        Args:
            x: Features with shape [batch, time, width].
            y: Labels with shape [batch, time]. Ignore -1.

        Returns:
            Whether all labels fit, the selected features and their labels.
        """
        half = max(1, y.shape[-1] // 2)
        active = y != -1
        indices = jax.vmap(lambda row: cls._positions(row, half))(active)
        gather: Callable[[Array, Array], Array] = jax.vmap(
            lambda a, i: jnp.take(
                a, i, axis=0, mode="clip", unique_indices=True, indices_are_sorted=True
            )
        )
        return (active.sum(-1) <= half).all(), gather(x, indices), gather(y, indices)

    @classmethod
    def run(cls, x: Array, w: Array, y: Array) -> Array:
        """Check every sequence before selecting the smaller matrix product.

        Args:
            x: Token features.
            w: Vocabulary weights.
            y: One label per token or -1 for ignored positions.

        Returns:
            Mean loss with every labeled position included.
        """
        fits, h, t = cls.select(
            x.reshape(-1, *x.shape[-2:]), y.reshape(-1, y.shape[-1])
        )
        loss: Array = lax.cond(
            fits, lambda: cls.match(h, w, t), lambda: cls.match(x, w, y)
        )
        return loss


class WindowRows(SequenceRows):
    r"""Read one contiguous window per sequence.

    Labels often cluster together in the answer to a prompt. This FlexTape
    can then read one continuous range of features and labels per sequence
    without looking up every position separately. In a sequence of length
    $T$, the first and last labels are at positions $f$ and $l$, counting
    from zero. A window of length $K$ starts at $a$.

    $$
    K=\max(1,\lfloor T/2\rfloor),\qquad
    a=\min(f,T-K),\qquad a\le f\le l<a+K.
    $$

    The rule starts the window at the first label unless it would run past
    the end. A sequence without labels uses the first window. If even one
    sequence has two labels too far apart to fit, the rule scores the full
    batch.

    References:
        ``jax.lax.dynamic_slice_in_dim`` reads a fixed number of rows at a variable start.
    """

    @classmethod
    def select(cls, x: Array, y: Array) -> tuple[Array, Array, Array]:
        """Locate a window containing every label in each sequence.

        Args:
            x: Features with shape [batch, time, width].
            y: Labels with shape [batch, time]. Ignore -1.

        Returns:
            Whether the windows cover every label, plus the features and labels in them.
        """
        length = y.shape[-1]
        half = max(1, length // 2)
        active = y != -1
        start = jnp.minimum(active.argmax(-1), length - half)
        last = jnp.where(active, jnp.arange(length), -1).max(-1)
        take: Callable[[Array, Array], Array] = jax.vmap(
            lambda a, i: lax.dynamic_slice_in_dim(a, i, half, axis=0)
        )
        return (last < start + half).all(), take(x, start), take(y, start)


class RankedRows(OrderedRows):
    r"""Write labeled rows directly into a shorter matrix.

    The model can skip ignored tokens by listing the positions it needs
    to read. This FlexTape calculates where each labeled token should
    write its features $x_i$ and label $y_i$. Its destination $r_i$ in
    the shorter matrix is the number of labels before position $i$.

    $$
    r_i=\sum_{j<i}\mathbf{1}_{y_j\ne-1},\qquad
    (X'_{r_i},y'_{r_i})=(x_i,y_i)\quad\text{if }y_i\ne-1.
    $$

    For example, the first two labeled tokens go to rows 0 and 1, however
    far apart they were. JAX computes these row numbers with a running count
    and drops writes for labels equal to $-1$. This avoids building a list
    of source positions but requires initializing the destination arrays
    $X'$ and $y'$.

    References:
        ``jax.numpy.cumsum`` computes the inclusive counts used to obtain each rank.
        ``jax.Array.at`` supports dropping writes outside the destination.
    """

    @classmethod
    def _pack(cls, x: Array, y: Array, limit: int) -> tuple[Array, Array]:
        """Drop writes for ignored positions and leave their output labels at -1."""
        active = y.ravel() != -1
        dest = jnp.where(active, jnp.cumsum(active) - 1, limit + jnp.arange(y.size))
        features = jnp.zeros((limit, x.shape[-1]), x.dtype)
        labels = jnp.full((limit,), -1, y.dtype)
        return (
            features.at[dest].set(
                x.reshape(-1, x.shape[-1]), mode="drop", unique_indices=True
            )[None],
            labels.at[dest].set(y.ravel(), mode="drop", unique_indices=True)[None],
        )


class ReplayRankedRows(RankedRows):
    r"""Recompute probabilities after writing each labeled row by rank.

    This FlexTape skips ignored positions by counting earlier labels. Token
    $i$ goes to row $r_i$ in the shorter matrix. For the scores $s_{r_i}$ in
    that row, the gradient of its loss $\ell_i$ uses a vector $e_{y_i}$ with
    a one at the target class $y_i$ and zeros elsewhere.

    $$
    r_i=\sum_{j<i}\mathbf{1}_{y_j\ne-1},\qquad
    \nabla_{s_{r_i}}\ell_i=\operatorname{softmax}(s_{r_i})-e_{y_i}.
    $$

    The forward pass saves the shorter matrix of scores in its original
    precision. The backward pass recomputes the probabilities for these
    rows. This repeats the exponentials but avoids retaining a float32
    probability for every class of every selected token.

    References:
        ``fusion_rows.RankedRows`` computes the destination rows.
        ``fusion_scores.ReplayScores`` reconstructs the probabilities.
    """

    _project = staticmethod(ReplayRows._project)


class SuffixRows(OrderedRows):
    r"""Pad the selected tokens with a suffix of ignored rows.

    A compiled projection needs a fixed number of rows even when the
    number of labels changes. Suppose $K$ of the $N$ input tokens have
    labels, at positions $i_0,\ldots,i_{K-1}$. If they fit in $M$ rows,
    this FlexTape picks the source index $j_r$ for each output row $r$.

    $$
    j_r=\begin{cases}
    i_r & 0\le r<K,\\
    N+r & K\le r<M.
    \end{cases}
    $$

    The first $K$ rows hold the labeled tokens. For each spare row, the
    rule deliberately requests a different position beyond the input.
    JAX fills these reads with zero features and label $-1$. This avoids
    searching for ignored tokens to fill the remaining rows.

    References:
        ``jax.numpy.take`` supplies the fill value for out-of-bounds indices.
    """

    @classmethod
    def _pack(cls, x: Array, y: Array, limit: int) -> tuple[Array, Array]:
        """Supply zero features and ignored labels for any unused slots."""
        idx = jnp.nonzero(y.ravel() != -1, size=limit, fill_value=y.size)[0]
        idx = jnp.where(idx < y.size, idx, y.size + jnp.arange(limit))

        def take(a: Array, fill: int) -> Array:
            """Use one sorted gather per array, including the padding indices."""
            return jnp.take(
                a,
                idx,
                axis=0,
                mode="fill",
                fill_value=fill,
                indices_are_sorted=True,
                unique_indices=True,
            )[None]

        return take(x.reshape(-1, x.shape[-1]), 0), take(y.ravel(), -1)


class TopRows(OrderedRows):
    r"""Rank labeled positions ahead of ignored ones.

    The shorter projection has room for $K$ tokens. To decide which rows
    to keep, this FlexTape gives each token a score $a_i$ of one if it
    has a label $y_i$ and zero if its label is $-1$. JAX returns the
    positions $J$ of the $K$ highest scores.

    $$
    a_i=\mathbf{1}_{y_i\ne-1},\qquad
    J=\operatorname{TopKIndices}(a,K).
    $$

    Labeled rows come before ignored rows. Earlier positions win ties,
    so the labeled rows stay in order. JAX selects the highest scores
    across the batch without keeping a running count of labels. If there
    are more than $K$ labels, the rule uses the full projection.

    References:
        ``jax.lax.top_k`` returns the selected indices and defines the tie order.
    """

    @classmethod
    def _pack(cls, x: Array, y: Array, limit: int) -> tuple[Array, Array]:
        """Keep the highest-ranked tokens, breaking ties by position."""
        _, idx = lax.top_k((y.ravel() != -1).astype(jnp.int32), limit)
        return x.reshape(-1, x.shape[-1])[idx][None], y.ravel()[idx][None]


class BlockRows(OrderedRows):
    r"""Drop whole groups of 32 ignored tokens.

    A long prompt may contain many consecutive tokens with label $-1$.
    This FlexTape looks up one group of 32 rows at a time. A group $B$
    counts as needed when any label $y_i$ in it differs from $-1$, making
    $a_B$ equal to one. The shorter matrix has room for $K$ rows.

    $$
    a_B=\max_{i\in B}\mathbf{1}_{y_i\ne-1},\qquad
    32\sum_B a_B\le K.
    $$

    One index now selects 32 rows, but even a single label keeps its
    entire group. The rule pads a partial last group with ignored labels.
    If the needed groups take more than $K$ rows, the model scores the
    full batch.

    References:
        ``theseus.model.loss.cross_entropy`` defines the ignored label used
        to decide which groups can be dropped.
    """

    @staticmethod
    def _fits(y: Array, limit: int) -> Array:
        """Count blocks containing at least one labeled position."""
        active = jnp.pad(y.ravel() != -1, (0, -y.size % 32))
        return active.reshape(-1, 32).any(-1).sum() <= limit // 32

    @classmethod
    def _pack(cls, x: Array, y: Array, limit: int) -> tuple[Array, Array]:
        """Keep every token from a selected block, including ignored neighbors."""
        pad = -y.size % 32
        labels = jnp.pad(y.ravel(), (0, pad), constant_values=-1).reshape(-1, 32)
        features = jnp.pad(x.reshape(-1, x.shape[-1]), ((0, pad), (0, 0))).reshape(
            -1, 32, x.shape[-1]
        )
        idx = cls._positions((labels != -1).any(-1), max(1, limit // 32))
        return features[idx].reshape(1, -1, x.shape[-1]), labels[idx].reshape(1, -1)
