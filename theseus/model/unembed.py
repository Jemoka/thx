"""Project tokens onto the vocabulary and compute mean cross-entropy.

    logits, loss = cross_entropy_from_residuals(x, wta, targets=targets)
    loss ≈ cross_entropy(logits, targets=targets).mean()

# Idea

The trick is to chunk the sequence into groups of
`NUM_TOKENS_PER_PROJECTION_CHUNK` tokens, do a rolling multiply-decode-softmax
using the ol' `jax.nn.logsumexp`, and then immediately accumulate that into
a loss in chunks of `NUM_TOKENS_PER_LOSS_CHUNK` tokens.

The pseudocode skips tokens marked with `targets[i] == -1`.

    num_tokens = max(1, (targets != -1).sum())
    loss = 0
    for positions, features, labels in projection_chunks(x, targets):
        logits = features @ wta.T
        output[:, positions] = logits  # JIT drops this for loss-only callers.
        for rows, t in loss_chunks(logits, labels):
            loss += cross_entropy(rows, t).sum()
            rows[:] = (softmax(rows) - one_hot(t)) / num_tokens

    return output, loss / num_tokens

# Some numbers to taste

    PGLE off     Run the chunked projection and loss above with JAX O2.
    PGLE on      Use three profiling runs to guide XLA scheduling at O2.
    Standard     Megatron's unfused `vocab_parallel_cross_entropy`.
    Fused        Megatron's `fused_vocab_parallel_cross_entropy`.
    TE           `parallel_cross_entropy` from NVIDIA Transformer Engine 2.22.0.
    TE + graph   Replay the TE forward and backward passes with a CUDA graph.

## Hoppers

One H100 NVL, BF16, 2,048 features per token.
We timed the vocabulary projection, mean cross-entropy and both gradients.
We discarded timings when another GPU client was detected.
Theseus uses JAX 0.10.2. Megatron Core 0.16.1 uses PyTorch 2.10.0.

Median time over 21 runs after warmup (ms, lower is better)

    +------------------+--------------------+-----------------------------------------+
    |      Shape       |      Theseus       |                 Megatron                |
    +--------+---------+----------+---------+----------+--------+--------+------------+
    | Tokens |   Vocab | PGLE off | PGLE on | Standard |  Fused |     TE | TE + graph |
    +--------+---------+----------+---------+----------+--------+--------+------------+
    |  4,096 |  65,536 |     7.64 |    7.54 |    11.93 |   9.87 |   6.96 |       7.02 |
    |  4,096 | 128,256 |    14.78 |   15.07 |    22.87 |  19.94 |  13.84 |      13.82 |
    | 16,384 |  65,536 |    30.77 |   30.74 |    48.56 |  44.79 |  29.80 |      29.83 |
    | 16,384 | 128,256 |    62.08 |   61.82 |   100.62 |  92.74 |  58.79 |      62.46 |
    | 32,768 |  65,536 |    61.66 |   61.45 |   103.57 |  95.12 |  59.81 |      67.66 |
    | 32,768 | 128,256 |   130.17 |  130.69 |   209.79 | 191.85 | 126.67 |     125.58 |
    +--------+---------+----------+---------+----------+--------+--------+------------+

Peak GPU memory above the inputs and weights (MiB, lower is better)
This includes the gradients. For TE + graph, we measured memory during capture.

    +------------------+--------------------+-----------------------------------------+
    |      Shape       |      Theseus       |                 Megatron                |
    +--------+---------+----------+---------+----------+--------+--------+------------+
    | Tokens |   Vocab | PGLE off | PGLE on | Standard |  Fused |     TE | TE + graph |
    +--------+---------+----------+---------+----------+--------+--------+------------+
    |  4,096 |  65,536 |      816 |     816 |    2,048 |  3,072 |  1,296 |      1,296 |
    |  4,096 | 128,256 |    1,562 |   1,562 |    4,008 |  6,012 |  2,521 |      2,522 |
    | 16,384 |  65,536 |      896 |     896 |    8,192 | 12,288 |  4,416 |      4,416 |
    | 16,384 | 128,256 |    1,642 |   1,642 |   16,032 | 24,048 |  8,581 |      8,582 |
    | 32,768 |  65,536 |    1,088 |   1,088 |   16,385 | 24,577 |  8,576 |      8,576 |
    | 32,768 | 128,256 |    1,706 |   1,706 |   32,065 | 48,097 | 16,661 |     16,662 |
    +--------+---------+----------+---------+----------+--------+--------+------------+

## Desktop Blackwells

One RTX PRO 6000 Blackwell, BF16, 2,048 features per token.
Each run projects onto the vocabulary, computes mean cross-entropy,
and returns the loss and gradients for `x` and `wta`.

Theseus uses JAX 0.10.2. Megatron Core 0.16.1 uses PyTorch 2.10.0.
Median time over 21 runs after warmup (ms, lower is better)

    +------------------+--------------------+-----------------------------------------+
    |      Shape       |      Theseus       |                 Megatron                |
    +--------+---------+----------+---------+----------+--------+--------+------------+
    | Tokens |   Vocab | PGLE off | PGLE on | Standard |  Fused |     TE | TE + graph |
    +--------+---------+----------+---------+----------+--------+--------+------------+
    |  4,096 |  65,536 |     9.37 |    9.39 |    17.76 |  16.90 |   9.69 |       9.58 |
    |  4,096 | 128,256 |    18.57 |   18.56 |    33.87 |  33.07 |  18.87 |      18.84 |
    | 16,384 |  65,536 |    37.74 |   37.76 |    68.17 |  65.27 |  37.25 |      37.09 |
    | 16,384 | 128,256 |    75.26 |   75.32 |   132.89 | 130.41 |  72.65 |      72.64 |
    +--------+---------+----------+---------+----------+--------+--------+------------+

Peak GPU memory above the inputs and weights (MiB, lower is better)
This includes the gradients.

    +------------------+--------------------+-----------------------------------------+
    |      Shape       |      Theseus       |                 Megatron                |
    +--------+---------+----------+---------+----------+--------+--------+------------+
    | Tokens |   Vocab | PGLE off | PGLE on | Standard |  Fused |     TE | TE + graph |
    +--------+---------+----------+---------+----------+--------+--------+------------+
    |  4,096 |  65,536 |      816 |     816 |    2,048 |  3,072 |  1,296 |      1,296 |
    |  4,096 | 128,256 |    1,562 |   1,562 |    4,008 |  6,012 |  2,521 |      2,522 |
    | 16,384 |  65,536 |      896 |     896 |    8,192 | 12,288 |  4,416 |      4,416 |
    | 16,384 | 128,256 |    1,642 |   1,642 |   16,032 | 24,048 |  8,581 |      8,582 |
    +--------+---------+----------+---------+----------+--------+--------+------------+

For TE + graph, we timed replay and measured memory during capture.

## Batched inputs

BF16 projection, mean cross-entropy and both gradients.
Median time in ms over 61 runs on one GPU or 25 on two (lower is better).

    +----------------------+---------+--------------------+----------+
    |         GPUs         |  Vocab  |      Theseus       | Megatron |
    +----------------------+---------+----------+---------+----------+
    |                      |         | PGLE off | PGLE on |       TE |
    +----------------------+---------+----------+---------+----------+
    | H100 NVL             | 128,256 |    66.14 |   66.47 |    61.95 |
    | RTX PRO 6000         | 128,256 |    75.14 |   75.33 |    74.53 |
    | 2x H100 NVL DP       |  32,768 |    11.55 |   11.54 |    10.33 |
    | 2x RTX PRO 6000 DP   |  32,768 |    13.58 |   13.56 |    13.66 |
    | 2x H100 NVL FSDP     |  32,768 |    11.81 |   11.86 |    10.55 |
    | 2x RTX PRO 6000 FSDP |  32,768 |    13.82 |   13.85 |    13.67 |
    | 2x H100 NVL DP       | 128,256 |    44.83 |   44.75 |    43.35 |
    | 2x RTX PRO 6000 DP   | 128,256 |    49.75 |   49.58 |    50.07 |
    | 2x H100 NVL FSDP     | 128,256 |    47.77 |   47.79 |    46.38 |
    | 2x RTX PRO 6000 FSDP | 128,256 |    51.30 |   51.39 |    52.11 |
    +----------------------+---------+----------+---------+----------+

Peak memory per GPU above inputs and weights, including gradients (MiB, lower is better).

    +----------------------+---------+--------------------+----------+
    |         GPUs         |  Vocab  |      Theseus       | Megatron |
    +----------------------+---------+----------+---------+----------+
    |                      |         | PGLE off | PGLE on |       TE |
    +----------------------+---------+----------+---------+----------+
    | H100 NVL             | 128,256 |    1,706 |   1,706 |    8,581 |
    | RTX PRO 6000         | 128,256 |    1,706 |   1,706 |    8,581 |
    | 2x H100 NVL DP       |  32,768 |      464 |     464 |    2,144 |
    | 2x RTX PRO 6000 DP   |  32,768 |      464 |     464 |    2,144 |
    | 2x H100 NVL FSDP     |  32,768 |      608 |     608 |    2,208 |
    | 2x RTX PRO 6000 FSDP |  32,768 |      608 |     608 |    2,208 |
    | 2x H100 NVL DP       | 128,256 |    1,642 |   1,642 |    4,541 |
    | 2x RTX PRO 6000 DP   | 128,256 |    1,642 |   1,642 |    4,541 |
    | 2x H100 NVL FSDP     | 128,256 |    2,356 |   2,356 |    5,042 |
    | 2x RTX PRO 6000 FSDP | 128,256 |    2,356 |   2,356 |    5,042 |
    +----------------------+---------+----------+---------+----------+

For 128,256 words we used 8 sequences of 2,048 tokens with 2,048 features.
For 32,768 words we used 4 sequences of 8,192 tokens with 1,024 features.
Both DP and FSDP split the batch. FSDP also shards the stored weights.
For two GPUs, dp_ranklocal_size was half the batch size.
These measurements used 4,096 tokens per projection and 256 per loss chunk.
On two GPUs we used PyTorch collectives around Megatron's projection and TE loss.
"""

from collections.abc import Callable
from functools import partial
import math

import jax
from jax import lax
from jax.custom_derivatives import CustomVJPPrimal, SymbolicZero
import jax.numpy as jnp

from theseus.model.axes import Axes, get_local_size_for

# The outer scan projects this many tokens per device onto the full vocabulary.
NUM_TOKENS_PER_PROJECTION_CHUNK = 4096

# Two loss chunks per projection keep the temporary logits buffer small.
NUM_TOKENS_PER_LOSS_CHUNK = 2048


# Smaller tiles limit the extra memory used by the transform and its derivative.
NUM_TOKENS_PER_TRANSFORMED_LOSS_CHUNK = 256

ScoreTransform = Callable[[jax.Array], jax.Array]


def unembed(
    x: jax.Array,
    wta: jax.Array,
    targets: jax.Array | None = None,
    *,
    score_transform: ScoreTransform | None = None,
) -> tuple[jax.Array, jax.Array | None]:
    """Project token features onto the vocabulary and optionally compute loss.

    Each row of ``z = x @ wta.T`` scores the vocabulary for one token.
    If you supply a function ``f``, the model returns ``s = f(z)``.
    For target ``t``, the loss is ``-log_softmax(s)[t]``.
    The transform runs before softmax, including when you request only loss.

    For example, smoothly limit scores to the interval (-15, 15) with

        score_transform=lambda z: 15 * jnp.tanh(z.astype(jnp.float32) / 15)

    Note:
        Both outputs share one projection. JIT drops unused logits.

    Args:
        x: Token features of shape [..., features].
        wta: Projection weights of shape [vocabulary, features].
        targets: Token indices of shape x.shape[:-1]. Use -1 to ignore a token.
        score_transform: A pure function of the scores, or None to leave them
            unchanged. It must preserve shape and process each token independently.
            It may change the floating-point dtype. The loss calls it on small
            groups of tokens, so it must give the same result for any group size.
            Use fixed constants, without closing over trainable parameters.

    Returns:
        Logits of shape [..., vocabulary] and mean cross-entropy.
        The loss is None when targets are omitted.
    """
    if targets is None:
        logits = x @ wta.T
        return score_transform(logits) if score_transform is not None else logits, None
    if targets.shape != x.shape[:-1]:
        raise ValueError("Expected one target per token")

    # Flax's axis rules may be out of scope when JAX traces the custom gradient.
    batch = max(1, targets.shape[0]) if targets.ndim > 1 else 1
    dp_ranklocal_size = get_local_size_for(Axes.BATCH, batch)
    dtype = jnp.result_type(x, wta)
    logits, loss = cross_entropy_from_residuals(
        x.astype(dtype), wta.astype(dtype), targets, dp_ranklocal_size, score_transform
    )
    # JAX drops the output transform when only the loss is used.
    return score_transform(logits) if score_transform is not None else logits, loss


@partial(jax.custom_vjp, nondiff_argnums=(3, 4))
def cross_entropy_from_residuals(
    x: jax.Array,
    wta: jax.Array,
    targets: jax.Array,
    dp_ranklocal_size: int | None = None,
    score_transform: ScoreTransform | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Return raw projections and mean loss over valid tokens.

    Args:
        x: One row of features per token.
        wta: One row of weights per vocabulary entry.
        targets: One vocabulary index per token, or -1 to ignore it.
        dp_ranklocal_size: Examples per device. Defaults to the full batch.
        score_transform: Transform scores for the loss only. ``unembed`` applies
            the same function to the returned logits when needed.

    Returns:
        The raw projection and mean loss over valid tokens.
    """
    outputs, _ = fwd(
        x, wta, targets, dp_ranklocal_size, score_transform, training=False
    )
    return outputs


def fwd(
    x: jax.Array,
    wta: jax.Array,
    targets: jax.Array,
    dp_ranklocal_size: int | None = None,
    score_transform: ScoreTransform | None = None,
    *,
    training: bool = True,
) -> tuple[
    tuple[jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array | None, jax.Array | None],
]:
    """Project each chunk once and optionally save loss gradients for `bwd`.

    Note:
        For a chunk of token features h, the projection is h @ wta.T.
        Once the row scan has replaced the logits with their gradients dz,
        the two matrix products are

            dx = dz @ wta
            dw = dz.T @ h

        Each projection chunk contributes to the same weight gradient.

    Args:
        x: Token features of shape [..., features].
        wta: Projection weights of shape [vocabulary, features].
        targets: One vocabulary index per token. Use -1 to ignore a token.
        dp_ranklocal_size: Examples per data-parallel rank, or None for the full batch.
        score_transform: Transform each group of scores before computing loss.
        training: Compute gradients alongside the loss.

    Returns:
        The pair (logits, loss) and the saved values (x, wta, dx, dw).
        Both gradients are None when training is False.
    """
    if isinstance(x, CustomVJPPrimal):
        x, wta, targets = jax.tree.map(lambda p: p.value, (x, wta, targets))

    # Scan the same token positions in every example. Flattening the batch
    # makes XLA gather examples from other devices before the scan.
    batch = max(1, targets.shape[0]) if targets.ndim > 1 else 1
    rows = x.reshape(batch, -1, x.shape[-1])
    labels = targets.reshape(batch, -1)
    length = rows.shape[1]

    local_batch = batch if dp_ranklocal_size is None else dp_ranklocal_size
    if local_batch < 1:
        raise ValueError("dp_ranklocal_size must be positive")
    chunk_size = max(1, NUM_TOKENS_PER_PROJECTION_CHUNK // local_batch)
    loss_tokens = NUM_TOKENS_PER_LOSS_CHUNK
    if score_transform is not None:
        loss_tokens = min(loss_tokens, NUM_TOKENS_PER_TRANSFORMED_LOSS_CHUNK)
    loss_chunk_size = max(1, loss_tokens // local_batch)
    if score_transform is None:
        # Keep complete loss chunks when this costs no extra projection.
        aligned = chunk_size - chunk_size % loss_chunk_size
        if aligned and math.ceil(length / aligned) == math.ceil(length / chunk_size):
            chunk_size = aligned
    scale = 1.0 / jnp.maximum(1, (labels != -1).sum()).astype(jnp.float32)

    def project(
        carry: tuple[jax.Array, jax.Array | None, jax.Array | None],
        chunk: tuple[jax.Array, jax.Array, jax.Array | int],
    ) -> tuple[tuple[jax.Array, jax.Array | None, jax.Array], jax.Array | None]:
        loss, dw, output = carry
        h, t, start = chunk
        # Use the same rounded logits for the target and logsumexp.
        logits = lax.optimization_barrier(h @ wta.T)  # type: ignore[no-untyped-call]
        # Under vmap the write clamps its index separately from the read,
        # preventing XLA from fusing the gradient and the in-place update.
        loss, dz = scan_rows(
            loss,
            logits,
            t,
            scale,
            training=training,
            chunk_size=loss_chunk_size,
            score_transform=score_transform,
        )
        # Write directly in batch order to avoid transposing all the logits.
        if output is not None:
            logits = lax.dynamic_update_slice_in_dim(output, logits, start, axis=1)
        if not training:
            return (loss, None, logits), None

        part = jnp.einsum("btv,btd->vd", dz, h)
        return (loss, part if dw is None else dw + part, logits), dz @ wta

    zero = jnp.zeros(batch, jnp.float32)
    if length <= chunk_size:
        (loss, dw, logits), dx = project((zero, None, None), (rows, labels, 0))
    else:
        pad = -length % chunk_size
        rows = jnp.pad(rows, ((0, 0), (0, pad), (0, 0)))
        labels = jnp.pad(labels, ((0, 0), (0, pad)), constant_values=-1)
        projection_chunks = (
            rows.reshape(batch, -1, chunk_size, x.shape[-1]).swapaxes(0, 1),
            labels.reshape(batch, -1, chunk_size).swapaxes(0, 1),
            jnp.arange(0, length, chunk_size),
        )
        initial = jnp.zeros_like(wta) if training else None
        output = jnp.empty((*labels.shape, wta.shape[0]), x.dtype)
        (loss, dw, logits), dx = lax.scan(
            project, (zero, initial, output), projection_chunks
        )
        logits = logits[:, :length]
        if dx is not None:
            dx = dx.swapaxes(0, 1).reshape(rows.shape)[:, :length]
    outputs = logits.reshape(*targets.shape, wta.shape[0]), loss.sum()
    return outputs, (x, wta, dx.reshape(x.shape) if dx is not None else None, dw)


def bwd(
    dp_ranklocal_size: int | None,
    score_transform: ScoreTransform | None,
    saved: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    g: tuple[jax.Array | SymbolicZero, jax.Array | SymbolicZero],
) -> tuple[jax.Array, jax.Array, None]:
    """Combine the gradients from logits and mean loss.

    Note:
        JAX passes a symbolic zero for each unused output. Loss-only
        callers skip both matrix products for the logits gradient.

    Args:
        dp_ranklocal_size: Only used to size chunks in the forward pass.
        score_transform: Its derivative is included in the saved loss gradients.
        saved: Inputs x and wta and their loss gradients.
        g: Gradients with respect to the logits and the loss.

    Returns:
        Gradients for x and wta, and None for integer targets.
    """
    x, wta, dx, dw = saved
    dlogits, dloss = g
    if not isinstance(dloss, SymbolicZero):
        dx = dx * dloss.astype(dx.dtype)
        dw = dw * dloss.astype(dw.dtype)
    if isinstance(dlogits, SymbolicZero):
        return dx, dw, None

    gx = dlogits @ wta
    gw = jnp.einsum("...v,...d->vd", dlogits, x)
    if isinstance(dloss, SymbolicZero):
        return gx, gw, None
    return dx + gx, dw + gw, None


cross_entropy_from_residuals.defvjp(fwd, bwd, symbolic_zeros=True)


def scan_rows(
    loss: jax.Array,
    logits: jax.Array,
    targets: jax.Array,
    scale: jax.Array,
    *,
    training: bool,
    chunk_size: int = NUM_TOKENS_PER_LOSS_CHUNK,
    score_transform: ScoreTransform | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Compute cross-entropy and its gradient for groups of complete rows.

    Note:
        For one token with logits z and target index t, compute in FP32

            lse = logsumexp(z)
            loss = (lse - z[t]) * scale
            dz[j] = (exp(z[j] - lse) - (j == t)) * scale

        Ignored tokens contribute zero loss and zero gradient.

    Args:
        loss: Loss accumulated per example over earlier chunks.
        logits: Scores of shape [..., tokens, vocabulary].
        targets: One vocabulary index per token, or -1 to ignore it.
        scale: Reciprocal of the valid token count across all chunks.
        training: Replace each group of logits with its gradients.
        chunk_size: Number of tokens from one example per step.
        score_transform: Transform each group of scores before computing loss.

    Returns:
        Updated loss and the logits buffer, containing gradients during training.
    """

    def step(
        state: tuple[jax.Array, jax.Array],
        start: jax.Array | int,
        size: int = chunk_size,
    ) -> tuple[tuple[jax.Array, jax.Array], None]:
        total, buffer = state
        tile = lax.dynamic_slice_in_dim(buffer, start, size, axis=-2)
        t = lax.dynamic_slice_in_dim(targets, start, size, axis=-1)
        valid = t != -1
        scores = tile
        if score_transform is not None:
            # Keep the pullback local to this tile, never the full projection.
            scores, pullback = jax.vjp(score_transform, tile)
            if scores.shape != tile.shape or not jnp.issubdtype(
                scores.dtype, jnp.floating
            ):
                raise ValueError(
                    "score_transform must return floating scores of the same shape"
                )
        target = jnp.take_along_axis(scores, jnp.where(valid, t, 0)[..., None], axis=-1)
        scores = scores.astype(jnp.float32)
        lse = jax.nn.logsumexp(scores, axis=-1)
        losses = lse - target[..., 0].astype(jnp.float32)
        total += jnp.where(valid, losses, 0.0).sum(axis=-1) * scale

        if training:
            p = jnp.exp(scores - lse[..., None])
            hit = jnp.arange(tile.shape[-1]) == t[..., None]
            dz = (p - hit) * jnp.where(valid, scale, 0.0)[..., None]
            if score_transform is not None:
                (dz,) = pullback(dz.astype(target.dtype))
            buffer = lax.dynamic_update_slice_in_dim(
                buffer, dz.astype(tile.dtype), start, axis=-2
            )
        return (total, buffer), None

    num_loss_chunks, remaining_tokens = divmod(logits.shape[-2], chunk_size)
    state = loss, logits
    if num_loss_chunks:
        starts = jnp.arange(num_loss_chunks) * chunk_size
        state, _ = lax.scan(step, state, starts)
    if remaining_tokens:
        start = num_loss_chunks * chunk_size
        state, _ = step(state, start, remaining_tokens)
    return state
