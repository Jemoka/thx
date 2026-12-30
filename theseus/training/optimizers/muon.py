"""Muon with Polar Express orthogonalization and NorMuon variance reduction.

# Distributed Muon

Unbatched Muon processes one kernel at a time and requests a replicated
layout (`P()`) for its momentum-adjusted gradient before Polar Express.
Grouped Muon stacks compatible matrices and shards the stack along its
leading axis. Each device runs Polar Express and NorMuon on whole matrices,
then redistributes the updates to their original layout.

# Dense GPT benchmark

Full training steps with grouped Muon on 4 H100s using a 6.85B GPT
(32 layers, width 4096), FP32 parameters and BF16 activations.
Batch counts 1024-token sequences across all devices.

    Layout             Batch    Tokens/s    Peak GiB/GPU
    ZeRO                   4       4,774           50.54
    FSDP + ZeRO            4       5,016           32.11
    FSDP + ZeRO           16      14,875           47.86
    TP=4                   4       5,203           37.24
    TP=4 + ZeRO            4       5,298           38.77

We used synthetic inputs, cuDNN attention, activation checkpointing and
JAX 0.10.2. Throughput uses the median of eight synchronized steps after
two warmups. Peak is the highest JAX allocator usage across devices through
the full-step run.
"""

import math
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple, cast

from flax.core import meta
import jax
import jax.numpy as jnp
import optax
from optax._src import base

from theseus.config import field
from .base import Optimizer
from .utils import MatrixGroup


# Polar Express coefficients for orthogonalization.
# From https://arxiv.org/pdf/2505.16932 (computed for num_iters=5, safety_factor=2e-2, cushion=2)
_POLAR_COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


@dataclass
class MuonConfig:
    # Muon-specific hyperparameters
    momentum: float = field("optimization/muon/momentum", default=0.95)
    ns_steps: int = field("optimization/muon/ns_steps", default=5)
    muon_beta2: float = field("optimization/muon/beta2", default=0.95)

    # LR multipliers relative to the base schedule LR (matrix params define the "1x" baseline)
    # Example raw values: matrix=0.02, embedding=0.3, unembedding=0.004, scalar=0.5
    # → multipliers: matrix=1.0, embedding=15.0, unembedding=0.2, scalar=25.0
    matrix_lr_multiplier: float = field(
        "optimization/muon/matrix_lr_multiplier", default=1.0
    )
    embedding_lr_multiplier: float = field(
        "optimization/muon/embedding_lr_multiplier", default=15.0
    )
    unembedding_lr_multiplier: float = field(
        "optimization/muon/unembedding_lr_multiplier", default=0.2
    )
    scalar_lr_multiplier: float = field(
        "optimization/muon/scalar_lr_multiplier", default=25.0
    )

    # AdamW hyperparameters for embedding / unembedding / scalar params.
    # Share paths with AdamWConfig so old/mixed configs compose without duplication.
    weight_decay: float = field("optimization/weight_decay", default=0.0)
    beta1: float = field("optimization/beta1", default=0.8)
    beta2: float = field("optimization/beta2", default=0.95)
    adam_eps: float = field("optimization/eps", default=1e-10)
    # > 0 clips the whole gradient tree by global norm before any branch
    clip_global_norm: float = field("optimization/muon/clip_global_norm", default=0.0)


_EMBED_KWS = {"embed", "wte", "wpe", "embedding", "token_embed"}
_UNEMBED_KWS = {"lm_head", "unembed", "unembedding"}


class MuonState(NamedTuple):
    """Per-parameter momentum, factored variance and shared update count."""

    momentum: Any  # pytree matching params: first-moment buffers
    second_moment: Any  # pytree matching params: factored second-moment buffers
    count: Any  # scalar step counter


@dataclass(frozen=True)
class MuonTransform:
    """Apply Nesterov momentum, Polar Express and NorMuon normalization.

    Attributes:
        momentum: Decay of the first moment.
        ns_steps: Number of Polar Express iterations (1–5).
        beta2: Decay of the factored second moment.
    """

    momentum: float = 0.95
    ns_steps: int = 5
    beta2: float = 0.95

    #### initialization ####

    @staticmethod
    def _factored_axis(shape: Any) -> int:
        return len(shape) - (1 if shape[-2] >= shape[-1] else 2)

    @staticmethod
    def _is_boxed_param(node: Any) -> bool:
        """True for a Flax sharding box around a real array, not a MaskedNode."""
        return meta.is_axis_metadata(node) and not isinstance(
            node.value, optax.MaskedNode
        )

    def init(self, params: Any) -> MuonState:
        """Initialize the optimizer buffers in the parameter layout.

        Args:
            params: Parameter tree, optionally carrying Flax logical axes.

        Returns:
            Zero momentum and variance with the shorter matrix axis reduced.
        """

        def variance(param: Any) -> Any:
            box = param if isinstance(param, meta.Partitioned) else None
            value = box.value if box is not None else param
            shape = list(value.shape)
            names = list(box.names) if box is not None else []
            if value.ndim >= 2:
                axis = self._factored_axis(shape)
                shape[axis] = 1
                # The reduced dimension has no logical axis in a factored statistic.
                # A short partition spec omits trailing replicated dimensions.
                if axis < len(names):
                    names[axis] = None
            zeros = jnp.zeros(shape, jnp.float32)
            return (
                box.replace(value=zeros, names=tuple(names))
                if box is not None
                else zeros
            )

        mu = jax.tree.map(jnp.zeros_like, params)
        nu = jax.tree.map(variance, params, is_leaf=self._is_boxed_param)
        count = jnp.zeros([], jnp.int32)
        return MuonState(mu, nu, count)

    #### whole-matrix operations ####

    @staticmethod
    def polar_express(matrix: jax.Array, num_steps: int) -> jax.Array:
        """Polar Express orthogonalization for each trailing 2D matrix (JAX port of the PyTorch kernel).

        Iteratively applies quintic Newton-Schulz-style iterations to compute the
        polar factor U of X ≈ U S V^T.  The coefficients maximise the slope at zero
        so the update is near-orthogonal after `num_steps` passes.

        Args:
            matrix: A batch of matrices shaped [..., rows, columns].
            num_steps: Number of iterations (1–5).

        Returns:
            Orthogonalized matrices of the original shape.
        """
        norm = jnp.linalg.norm(matrix, axis=(-2, -1), keepdims=True)
        x = matrix / (norm * 1.02 + 1e-6)
        # Form the smaller Gram matrix. The leading axes index independent matrices.
        tall = x.shape[-2] >= x.shape[-1]
        for a, b, c in _POLAR_COEFFS[:num_steps]:
            gram = x.mT @ x if tall else x @ x.mT
            poly = b * gram + c * (gram @ gram)
            x = a * x + (x @ poly if tall else poly @ x)
        return cast(jax.Array, x)

    #### optimizer step ####

    def update(
        self, updates: Any, state: MuonState, params: Any = None
    ) -> tuple[Any, MuonState]:
        """Compute directions and update the per-matrix statistics.

        Args:
            updates: Gradient tree matching the parameters.
            state: Buffers from initialization or the previous step.
            params: Optional parameters accepted for Optax compatibility.

        Returns:
            Update directions in the original layout and the next state.
        """
        # --- 1. Nesterov momentum (mirrors PyTorch's lerp_ pair) ---
        mu = jax.tree.map(
            lambda m, g: self.momentum * m + (1 - self.momentum) * g,
            state.momentum,
            updates,
        )
        nesterov = jax.tree.map(
            lambda m, g: (1 - self.momentum) * g + self.momentum * m, mu, updates
        )
        # --- 2. Polar Express orthogonalization for matrix params ---
        # Keep each array with its logical axes, including the factored variance.
        directions, structure = jax.tree.flatten(nesterov, is_leaf=self._is_boxed_param)
        variances = jax.tree.leaves(state.second_moment, is_leaf=self._is_boxed_param)
        for group in MatrixGroup.groups(directions):
            x = group.stack(directions)
            variance = group.stack(variances)
            orth_grad = self.polar_express(x.astype(jnp.float32), self.ns_steps)
            # Rectangular correction: scale by sqrt(max(1, M/N))
            # Flax kernels are [in, out]: the canonical max(1, out/in)**0.5 step
            # scale is shape[-1]/shape[-2]
            rect_scale = math.sqrt(max(1.0, x.shape[-1] / x.shape[-2]))
            # --- 3. NorMuon variance reduction ---
            orth_grad = (orth_grad * rect_scale).astype(x.dtype)
            grad_f32 = orth_grad.astype(jnp.float32)
            red_axis = self._factored_axis(orth_grad.shape)
            reduction_size = orth_grad.shape[red_axis]
            mean_square = jnp.mean(grad_f32**2, axis=red_axis, keepdims=True)
            new_variance = (1.0 - self.beta2) * mean_square + self.beta2 * variance

            # Preserve each matrix's original norm after adaptive scaling.
            sum_square = mean_square * reduction_size
            original_norm = jnp.sqrt(jnp.sum(sum_square, axis=(-2, -1), keepdims=True))
            step_size = jnp.maximum(new_variance, 1e-10) ** -0.5
            scaled_norm = jnp.sqrt(
                jnp.sum(sum_square * step_size**2, axis=(-2, -1), keepdims=True)
            )
            scale = step_size * (original_norm / jnp.maximum(scaled_norm, 1e-10))
            direction = (orth_grad * scale).astype(x.dtype)
            group.unstack(direction, directions)
            group.unstack(new_variance, variances)
        direction_tree = jax.tree.unflatten(structure, directions)
        nu = jax.tree.unflatten(structure, variances)
        return direction_tree, MuonState(mu, nu, state.count + 1)

    #### mixed optimizer ####

    @staticmethod
    def label_params(params: Any) -> Any:
        """Classify each parameter leaf for :func:`optax.multi_transform`.

        Labels:
          ``'matrix'``      – 2-D+ params that are not embeddings/output (→ Muon)
          ``'embedding'``   – 2-D params whose path contains an embedding keyword
          ``'unembedding'`` – 2-D params whose path contains an unembedding keyword
          ``'scalar'``      – 0-D or 1-D params (biases, norms, scalars)

        The path matching is intentionally conservative and keyword-based; pass a
        custom ``param_labels`` callable to :func:`muon` for non-standard layouts.
        """

        def _classify(path: Any, leaf: jax.Array | meta.Partitioned[jax.Array]) -> str:
            path_str = ".".join(
                k.key if hasattr(k, "key") else str(k) for k in path
            ).lower()
            value = leaf.value if isinstance(leaf, meta.Partitioned) else leaf
            if value.ndim <= 1:
                return "scalar"
            if any(kw in path_str for kw in _UNEMBED_KWS):
                return "unembedding"
            if any(kw in path_str for kw in _EMBED_KWS):
                return "embedding"
            return "matrix"

        return jax.tree_util.tree_map_with_path(
            _classify, params, is_leaf=meta.is_axis_metadata
        )


def muon(
    lr: optax._src.base.Schedule | float,
    cfg: MuonConfig,
    param_labels: Callable[[Any], Any] | None = None,
) -> optax.GradientTransformation:
    """Muon + AdamW mixed optimizer, mirroring the :func:`adamw` API.

    Applies the Muon update (momentum → Polar-Express orthogonalization →
    NorMuon variance reduction) to matrix-shaped parameters, and standard
    AdamW to embedding, unembedding, and scalar parameters.  Each group is
    scaled by its own LR multiplier relative to the base schedule.
    Weight decay is applied only to the Muon parameter group.

    Args:
        lr:           Base LR schedule (``step → float``) or constant float.
                      Matrix params receive ``lr * cfg.matrix_lr_multiplier``.
        cfg:          :class:`MuonConfig` with all hyperparameters.
        param_labels: Optional callable ``params → labels_pytree``.  If
                      ``None``, :meth:`MuonTransform.label_params` is used (path-keyword
                      heuristic).  Pass a custom callable for architectures
                      with non-standard naming.

    Returns:
        An :class:`optax.GradientTransformation`.
    """

    def _scaled(multiplier: float) -> optax._src.base.Schedule | float:
        if callable(lr):
            return lambda step: lr(step) * multiplier
        return lr * multiplier

    weight_decay = cfg.weight_decay

    def _cautious_weight_decay(
        updates: Any, state: Any, params: Any = None
    ) -> tuple[Any, Any]:
        """Apply weight decay only where the update and parameter agree in sign.

        This is the "cautious" variant from the reference implementation:
          update += weight_decay * param * (update * param >= 0)
        """

        if params is None or weight_decay == 0.0:
            return updates, state

        def _apply(u: jax.Array, p: jax.Array) -> jax.Array:
            mask = (u * p >= 0).astype(u.dtype)
            return u + weight_decay * p * mask

        return jax.tree.map(_apply, updates, params), state

    transform = MuonTransform(cfg.momentum, cfg.ns_steps, cfg.muon_beta2)
    matrix_tx = optax.chain(
        base.GradientTransformation(transform.init, transform.update),
        base.GradientTransformation(lambda _: (), _cautious_weight_decay),
        optax.scale_by_learning_rate(_scaled(cfg.matrix_lr_multiplier)),
    )

    def _adamw_tx(multiplier: float) -> optax.GradientTransformation:
        return optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.scale_by_adam(b1=cfg.beta1, b2=cfg.beta2, eps=cfg.adam_eps),
            optax.scale_by_learning_rate(_scaled(multiplier)),
        )

    tx = optax.multi_transform(
        transforms={
            "matrix": matrix_tx,
            "embedding": _adamw_tx(cfg.embedding_lr_multiplier),
            "unembedding": _adamw_tx(cfg.unembedding_lr_multiplier),
            "scalar": _adamw_tx(cfg.scalar_lr_multiplier),
        },
        param_labels=param_labels
        if param_labels is not None
        else MuonTransform.label_params,
    )
    if cfg.clip_global_norm > 0:
        return optax.chain(optax.clip_by_global_norm(cfg.clip_global_norm), tx)
    return tx


Muon = Optimizer(MuonConfig, muon)
