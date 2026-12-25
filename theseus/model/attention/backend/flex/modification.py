"""Move token data with the corresponding Q or K tile in Flex."""

from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
from jax.extend import core
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as gpu

from ...modifier import FetchWith
from ..base import ModifierInputs


class ModifierTile(NamedTuple):
    """Fetch score modifier inputs alongside their query or key tile.

    The fixed side uses one buffer. The streamed side alternates between
    two. Forward and dQ keep queries fixed. dK/dV keep keys fixed.
    Each token copy shares the arrival barrier of its Q or K tile.
    """

    modification: ModifierInputs
    first_head: jax.Array | None

    @property
    def fetch_with(self) -> FetchWith | None:
        """Tell the pipeline which transfer carries the token data."""
        return self.modification.module.FETCH_WITH

    def buffers(self, rows: int, columns: int, *, transpose: bool = False) -> Any:
        """Reserve shared memory for the modifier's token data.

        Args:
            rows: Number of fixed tokens per tile.
            columns: Number of streamed tokens per tile.
            transpose: Set True when keys stay fixed.

        Returns:
            One buffer per fixed input, two per streamed input.
        """
        fixed = (self.fetch_with is FetchWith.QUERY) != transpose
        shape = (1, rows) if fixed else (2, columns)
        return jax.tree.map(
            lambda _: gpu.SMEM(shape, jnp.float32), self.modification.data
        )

    def arrivals(self, side: FetchWith, copies: int = 1) -> int:
        """Count the copies that must finish before reading a tile.

        Args:
            side: Which tokens the kernel is fetching.
            copies: Number of transfers already using the barrier.

        Returns:
            Total transfers, including the modifier's token arrays.
        """
        if self.fetch_with is side:
            copies += len(jax.tree.leaves(self.modification.data))
        return copies

    def fetch(
        self, buffers: Any, batch: jax.Array, start: jax.Array, slot: Any, barrier: Any
    ) -> None:
        """Copy the token data alongside its query or key tile.

        Args:
            buffers: Destination buffers in shared memory.
            batch: Example index.
            start: First token index in the transfer.
            slot: Destination buffer index.
            barrier: Signals when all copies finish.
        """
        for source, buffer in zip(
            jax.tree.leaves(self.modification.data),
            jax.tree.leaves(buffers),
            strict=True,
        ):
            region = pl.ds(start, buffer.shape[1])
            gpu.copy_gmem_to_smem(source.at[batch, region], buffer.at[slot], barrier)

    def _read_inputs(
        self,
        buffers: Any,
        slot: jax.Array,
        scores: jax.Array,
        head: jax.Array,
        layout: Any,
        transpose: bool,
    ) -> tuple[Any, Any, jax.Array]:
        """Broadcast fixed tokens along rows and streamed tokens along columns."""
        fixed = (self.fetch_with is FetchWith.QUERY) != transpose
        axis = 0 if fixed else 1

        def read(buffer: Any) -> jax.Array:
            vector = gpu.load(
                buffer.at[0 if fixed else slot], (), layout=layout.reduce(1 - axis)
            )
            return cast(
                jax.Array,
                gpu.layout_cast(
                    jax.lax.broadcast_in_dim(vector, scores.shape, (axis,)), layout
                ),
            )

        if self.first_head is not None:
            head = head + self.first_head[()]
        variables = jax.tree.map(lambda ref: ref[()], self.modification.variables)
        return variables, jax.tree.map(read, buffers), head

    def apply(
        self,
        buffers: Any,
        slot: jax.Array,
        scores: jax.Array,
        i: jax.Array,
        j: jax.Array,
        head: jax.Array,
        layout: Any,
    ) -> jax.Array:
        """Modify a tile of attention scores.

        Args:
            buffers: Shared memory holding the current token data.
            slot: Buffer index of the current tile.
            scores: Scaled query-key products.
            i: Query indices, including left padding.
            j: Key indices, including left padding.
            head: Device-local query head index.
            layout: Register layout of the score tile.

        Returns:
            Modified FP32 scores with the original tile shape.
        """
        variables, data, head = self._read_inputs(
            buffers, slot, scores, head, layout, False
        )
        logits = cast(
            jax.Array,
            self.modification.module.apply(
                variables, scores, i, j, head=head, modifications=data
            ),
        )
        return jnp.broadcast_to(logits, scores.shape).astype(jnp.float32)

    def derivatives(
        self,
        buffers: Any,
        slot: jax.Array,
        scores: jax.Array,
        i: jax.Array,
        j: jax.Array,
        head: jax.Array,
        layout: Any,
        transpose: bool,
    ) -> tuple[jax.Array, Any]:
        """Differentiate the modifier at each score in a tile.

        Args:
            buffers: Shared memory holding the current token data.
            slot: Buffer index of the current tile.
            scores: Scaled query-key products.
            i: Query indices, including left padding.
            j: Key indices, including left padding.
            head: Device-local query head index.
            layout: Register layout of the score tile.
            transpose: Set True when keys occupy the rows.

        Returns:
            Modified scores and their derivatives with respect to the
            original scores, shared weights and token data for this pass.
        """
        variables, data, head = self._read_inputs(
            buffers, slot, scores, head, layout, transpose
        )
        owns_data = (self.fetch_with is FetchWith.QUERY) != transpose

        def differentiate(
            score: jax.Array,
            query: jax.Array,
            key: jax.Array,
            weights: Any,
            tokens: Any,
        ) -> Any:
            def modify(value: jax.Array, params: Any, features: Any) -> jax.Array:
                logits = cast(
                    jax.Array,
                    self.modification.module.apply(
                        params, value, query, key, head=head, modifications=features
                    ),
                )
                return jnp.asarray(logits, jnp.float32)

            logit, pullback = jax.vjp(modify, score, weights, tokens)
            ds, dweights, dtokens = pullback(jnp.ones_like(logit))
            return logit, (
                ds,
                None if transpose else dweights,
                dtokens if owns_data else None,
            )

        tile = jax.vmap(jax.vmap(differentiate))
        # Give each score its own scalar weight through the pullback.
        # Shared parameters are reduced after applying the softmax gradient.
        weights = jax.tree.map(lambda x: jnp.broadcast_to(x, scores.shape), variables)
        args = (scores, i, j, weights, data)
        program, outputs = jax.make_jaxpr(tile, return_shape=True)(*args)

        # Mosaic cannot lower add_any, which JAX uses to combine gradient
        # contributions when a modifier reads the same input more than once.
        # These are ordinary floating point values. Rewrite only this tile's
        # pullback, leaving the process-wide JAX lowering rules untouched.
        equations = [
            eq.replace(primitive=core.primitives.add_p)
            if eq.primitive is core.primitives.add_jaxvals_p
            else eq
            for eq in program.jaxpr.eqns
        ]
        program = program.replace(jaxpr=program.jaxpr.replace(eqns=equations))  # type: ignore[no-untyped-call]
        values = core.jaxpr_as_fun(program)(*jax.tree.leaves(args))
        return cast(
            tuple[jax.Array, Any],
            jax.tree.unflatten(jax.tree.structure(outputs), values),
        )
