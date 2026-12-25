"""Masked softmax attention heatmap for one example and query head.

Combine this unregistered template with your trainer (analysis first)::

    @analysis(
        "gpt/analyze/attention"
    )
    class GPTAttention(
        AttentionHeatmapAnalysis,
        GPTPretrain,
    ):
        pass

The trainer supplies MODEL, DATASET, and restoration/surgery. CONFIG defaults to
AttentionAnalysisConfig, extending BaseTrainerConfig. For a custom trainer config,
inherit both schemas in a dataclass and set CONFIG on the concrete analysis. This adds
analysis/layer, sample, head, max_tokens to its configuration. Layer indices
follow discovery order. Execute with base=checkpoint through the job lifecycle.

This analyzes full-sequence batches, not KV-cache decoding. All hosts compute;
only the bounded attention matrix is gathered, then host zero creates a CPU plot.
Softmax uses all keys before cropping: displayed rows can sum to less than one
when undisplayed keys receive attention. An entirely masked row is shown as zero.
"""

from dataclasses import dataclass
from typing import Any, Generic, TypeVar

import jax
import jax.numpy as jnp
import flax.linen as nn
from matplotlib.figure import Figure
import numpy as np
import seaborn as sns

from theseus.config import field
from theseus.model.attention import (
    GroupedSelfAttention,
    SelfAttention,
)
from theseus.model.attention.backend import BaseAttentionBackend
from theseus.model.attention.backend.base import Inputs, QueryHeads
from theseus.model.attention.modifier import FetchWith
from theseus.model.debug import DebugInputs
from theseus.training.base import BaseTrainerConfig, M

from .base import AnalysisBase
from .plots import BLUE


@dataclass
class AttentionAnalysisConfig(BaseTrainerConfig):
    layer: int = field("analysis/layer", default=0)
    sample: int = field("analysis/sample", default=0)
    head: int = field("analysis/head", default=0)
    max_tokens: int = field("analysis/max_tokens", default=128)


C = TypeVar("C", bound=AttentionAnalysisConfig)


class AttentionHeatmapAnalysis(AnalysisBase[C, M], Generic[C, M]):
    """Unregistered analysis template; put it before your trainer in the bases."""

    TARGET = (SelfAttention, GroupedSelfAttention)
    NAME = "attention"
    CONFIG: type[Any] = AttentionAnalysisConfig

    def select(self, paths: list[str]) -> str:
        index = self.args.layer
        if not 0 <= index < len(paths):
            raise ValueError(f"analysis/layer must be between 0 and {len(paths) - 1}")
        return paths[index]

    def analyze(
        self,
        layer: nn.Module | list[nn.Module],
        inputs: DebugInputs | list[DebugInputs],
    ) -> jax.Array:
        assert not isinstance(layer, list) and isinstance(inputs, DebugInputs)
        if self.args.max_tokens <= 0:
            raise ValueError("analysis/max_tokens must be positive")
        weights = self.attention_weights(
            layer,
            inputs,
            sample=self.args.sample,
            head=self.args.head,
            max_queries=self.args.max_tokens,
        )
        return weights[0, : self.args.max_tokens, : self.args.max_tokens]

    @staticmethod
    def attention_weights(
        layer: nn.Module,
        inputs: DebugInputs,
        *,
        sample: int = 0,
        head: int | None = None,
        max_queries: int | None = None,
    ) -> jax.Array:
        """Inspect one example using the layer's projections and mask.

        Args:
            layer: Bound dot-product attention layer.
            inputs: Captured arguments from a full sequence.
            sample: Zero-based batch index.
            head: Query head to inspect. None selects all heads.
            max_queries: Optional row limit. Keep every key for softmax.

        Returns:
            Probabilities shaped [selected heads, queries, keys].

        Raises:
            ValueError: An index is out of range or the layer uses a KV cache.
        """
        if not 0 <= sample < inputs.x.shape[0] or (
            head is not None and not 0 <= head < layer.projector.n_head
        ):
            raise ValueError("analysis/sample or analysis/head is out of range")
        if layer.has_variable("cache", "cache_index"):
            raise ValueError(
                "QK analysis requires a full-sequence trace without KV cache"
            )

        options = dict(inputs.get("kwargs", {}))
        padding = inputs.get("padding_mask")
        positions = inputs.get("positions")
        if "token_index" in inputs:
            positions, padding = layer.fork_positions_and_padding(
                inputs.token_index, padding, inputs.cumulative_scores
            )
            options["cumulative_scores"] = inputs.cumulative_scores
        if padding is not None:
            padding = padding.astype(jnp.bool_)
        if "query_input" in inputs:
            options["query_input"] = inputs.query_input
        heads, padding, _, _ = layer.compute_inputs(
            inputs.x, padding, positions=positions, cache_max_len=None, **options
        )
        heads = layer.core.preprocess_qkv(heads, **options)
        mask = inputs.get("attention_mask")
        if mask is None:
            mask = layer.build_mask(heads.q, heads.k, **options)

        batch = slice(sample, sample + 1)
        query_heads = key_heads = slice(None)
        if head is not None:
            # Consecutive query heads share a key/value head in GQA.
            kv_head = head // (heads.q.shape[2] // heads.k.shape[2])
            query_heads = slice(head, head + 1)
            key_heads = slice(kv_head, kv_head + 1)
        rows = slice(max_queries)
        if isinstance(mask, jax.Array):
            mask = mask[
                batch if mask.shape[0] > 1 else slice(None),
                query_heads if mask.shape[1] > 1 else slice(None),
                rows,
            ]
        modifier = getattr(layer, "modifier", None)
        data = jax.tree.map(lambda x: x[batch], inputs.get("modifications"))
        if modifier is not None and modifier.FETCH_WITH is FetchWith.QUERY:
            data = jax.tree.map(lambda x: x[:, rows], data)
        selected = Inputs.new(
            heads.q[batch, rows, query_heads],
            heads.k[batch, :, key_heads],
            heads.v[batch, :, key_heads],
            mask=mask,
            padding_mask=padding[batch] if padding is not None else None,
            modifier=modifier,
            modifications=data,
        )
        if head is not None:
            selected = selected._replace(
                query_heads=QueryHeads(heads.q.shape[2], jnp.asarray(head))
            )
        return BaseAttentionBackend.attention_weights(selected)[0]

    def plot(self, results: np.ndarray) -> Figure:
        return self.heatmap(
            results,
            vmin=0,
            vmax=1,
            cmap=sns.light_palette(BLUE, as_cmap=True),
            title="Attention",
            xlabel="Key token",
            ylabel="Query token",
            cbar_kws={"label": "Weight"},
        )
