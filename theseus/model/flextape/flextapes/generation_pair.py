"""Share a vocabulary read between two single-token projections."""

from typing import Any

import jax
import jax.numpy as jnp
from jax import Array, lax

from theseus.model.flextape import FlexTape
from .generation import Graph, Inputs, SplitProjection


class PairHead(FlexTape):
    r"""Score two tokens with one reduction over the vocabulary weights.

    Two prompts share the same vocabulary table. For each entry, the model
    multiplies the same row of weights $w$ by the two final token vectors $x$ and
    $y$. Here $j$ indexes features and $r$ rounds a value to bfloat16.

    $$
    (s_x,s_y)=
    r\left(\sum_j r(w_j)\,(x_j,y_j)\right).
    $$

    This FlexTape accumulates the two scores together in float32. One read of a
    weight can serve both sums. It handles exactly two prompts on one device.
    Changing the order of addition can change which token the sampler picks. JAX
    still differentiates the original matrix product.

    References:
        [GPT, Fast](https://pytorch.org/blog/accelerating-generative-ai-2/)
        explains how reading weights can limit small-batch inference.
        The paired reduction here targets that cost.
    """

    NICE = -15

    @classmethod
    def match_inputs(cls, producers: Graph) -> Inputs:
        """Identify two tokens and an explicitly converted vocabulary table.

        Args:
            producers: Operations in the forward pass.

        Yields:
            Token features and original weights for a two-lane reduction.
        """
        if jax.sharding.get_abstract_mesh().size > 1:
            return
        for x, table, _ in SplitProjection._projections(producers):
            cast = producers.get(table)
            if (
                x.shape[:-1] == (2, 1)
                and x.dtype == jnp.bfloat16
                and cast is not None
                and cast.primitive is lax.convert_element_type_p
            ):
                yield x, cast.invars[0].aval

    @staticmethod
    def match(x: Array, table: Array) -> Array:
        """Score two prompts using bfloat16 vocabulary weights.

        Args:
            x: One token for each of two prompts.
            table: Vocabulary features before rounding.

        Returns:
            The two rows of scores.
        """
        return x @ table.astype(jnp.bfloat16).T

    @staticmethod
    @jax.custom_jvp
    def run(x: Array, table: Array) -> Array:
        """Accumulate two independent sums per vocabulary entry.

        Args:
            x: One token for each of two prompts.
            table: Vocabulary features before rounding.

        Returns:
            Two rows of scores rounded to the token dtype.
        """
        weights = lax.reduce_precision(table.astype(jnp.float32), 8, 7)
        rows = lax.reduce_precision(x.astype(jnp.float32), 8, 7)
        zero = jnp.zeros((), jnp.float32)
        pair = lax.reduce(
            (weights * rows[0], weights * rows[1]),
            (zero, zero),
            lambda a, b: (a[0] + b[0], a[1] + b[1]),
            (1,),
        )
        return jnp.stack(pair)[:, None, :].astype(x.dtype)

    @staticmethod
    def _jvp(primals: Any, tangents: Any) -> Any:
        """Differentiate the original dot product in the original order."""
        return PairHead.run(*primals), jax.jvp(PairHead.match, primals, tangents)[1]


PairHead.run.defjvp(PairHead._jvp)
