"""Move the final-position slice across operations that never mix tokens."""

from abc import abstractmethod
from collections.abc import Iterable
from typing import Any

import jax
from jax import Array, lax

from theseus.model.flextape import FlexTape
from .generation import Graph, Inputs, SplitProjection
from .generation_layers import TokenLayer


class LastRow(TokenLayer, FlexTape):
    r"""Select the last row of each token input before applying a known layer.

    Some layers process every token even when the caller keeps only the final
    result. If a layer $f$ handles each token independently, the last row of its
    output depends only on the last row of each input. Here $L$ selects that row
    from each sequence, $X$ and $Y$ hold token features, and $W$ holds the layer
    parameters.

    $$
    L\bigl(f(X,Y,W)\bigr) = f\bigl(L(X),L(Y),W\bigr).
    $$

    Each subclass uses ``token_inputs`` to say how many arguments at the start
    contain token rows. This rule selects the last row of each of those arguments
    before calling the layer. It leaves the parameters intact. Attention mixes
    information across tokens, so this shortcut would give the wrong result there.

    References:
        theseus.model.layers.layernorm.LayerNorm is one example of a layer
        whose feature reductions stay within each token.
    """

    NICE = -19
    token_inputs = 1

    @staticmethod
    def _matrices(producers: Graph, x: Any) -> Inputs:
        """Read compatible feature and matrix shapes from the actual projections."""
        for eq in producers.values():
            if eq.primitive is lax.dot_general_p:
                row, weight = (v.aval for v in eq.invars[:2])
                if (
                    row.shape == x.shape
                    and weight.ndim == 2
                    and weight.shape[0] == x.shape[-1]
                ):
                    yield row, weight

    @staticmethod
    def _vectors(producers: Graph, x: Any) -> Iterable[Any]:
        """Find feature scales in the graph, preserving their original dtype."""
        return dict.fromkeys(
            v.aval
            for eq in producers.values()
            for v in eq.invars
            if v.aval.shape == (x.shape[-1],)
        )

    @classmethod
    def match_inputs(cls, producers: Graph) -> Inputs:
        """Trace the layer only for arrays with a final-position slice.

        Args:
            producers: Operations in the forward pass.

        Yields:
            The layer inputs with shapes compatible with that slice.
        """
        for x in dict.fromkeys(
            v.aval for v in SplitProjection.last_row_sources(producers)
        ):
            yield from cls._arguments(producers, x)

    @staticmethod
    def _arguments(producers: Graph, x: Any) -> Inputs:
        """Start with a single sequence for layers without weights."""
        yield (x,)

    @staticmethod
    @abstractmethod
    def _layer(*args: Any, **kwargs: Any) -> Any:
        """Describe one tokenwise computation shared by both paths."""

    @classmethod
    def match(cls, *args: Array) -> Any:
        """Compute the layer before selecting its final outputs.

        Args:
            *args: Token inputs followed by the layer parameters.

        Returns:
            The last position of each output, retaining its token axis.
        """
        return jax.tree.map(lambda y: y[..., -1:, :], cls._layer(*args))

    @classmethod
    def run(cls, *args: Array) -> Any:
        """Keep the last token before applying the same layer.

        Args:
            *args: Token inputs followed by the layer parameters.

        Returns:
            The selected outputs, computed without earlier tokens.
        """
        rows = (x[..., -1:, :] for x in args[: cls.token_inputs])
        return cls._layer(*rows, *args[cls.token_inputs :])
