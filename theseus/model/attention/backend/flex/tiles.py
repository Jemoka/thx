"""Choose which keys to fetch for a group of queries.

A tile is a rectangle in the attention table. Token and tile numbers
start at zero. Forward and dQ hold one query tile fixed and visit key
tiles across its row. dK and dV hold a key tile fixed and visit query
tiles down its column.

Which tiles can we skip?

Imagine six tokens and two tokens per tile. Each digit on the left is
mask(i, j, head). A 1 means query i can read key j before padding.
Each digit on the right summarizes a whole tile.

                key j                          key tile
             01   23   45                       0  1  2
           +----+----+----+                   +---------
         0 | 00 | 00 | 00 |                 0 | 0  0  0
         1 | 00 | 00 | 00 |                   |
           +----+----+----+                   |
 query i 2 | 10 | 00 | 01 |      query tile 1 | 1  0  1
         3 | 01 | 00 | 00 |                   |
           +----+----+----+                   |
         4 | 00 | 11 | 00 |                 2 | 0  1  0
         5 | 00 | 10 | 00 |
           +----+----+----+

    0   Skip this tile. No pair is visible.
    1   Fetch this tile. At least one pair is visible.

A 1 does not mean every pair is visible. For example, only query 2
can read key 5. After fetching key tile 2, visibility() checks each
pair in the tile and excludes padded keys. If key 5 is padding, this
tile contributes nothing even though we fetched it.

How does a loop find the next tile?

For a custom mask, store the numbers of the nonempty tiles in row
order. Each row gets a start and an exclusive stop in this list.

    query tile     start    stop     key tiles to fetch
         0           0        0     []
         1           0        2     [0, 2]
         2           2        3     [1]

    offsets[head] = [0, 0, 2, 3]       one more entry than rows
    position          0  1  2
    indices        = [0, 2, 1]         shared across all heads

For query tile 1, square_bounds(head, 1) returns (0, 2). On the second
iteration position is 1, but tile_number(1) is 2. Fetch keys 4 and 5,
skipping keys 2 and 3. Multiplying the position by the tile width would
fetch the wrong keys. bounds(head, 2) takes the first token of this row
instead of its tile number. It works for rectangular tiles too.

The next head starts at the previous head's final offset. A completely
empty mask gets a one-element buffer for Pallas, with all offsets zero.
No loop reads that placeholder. If every tile has at least one pair,
the loop visits every tile in order and needs neither array.

For dK and dV, transpose the tile table before building the lists.
The same example gives key tile 0 the list [1], tile 1 the list [2]
and tile 2 the list [1]. The mask still takes (query, key, head).

When can we compute the bounds directly?

A window containing the query has no gaps. If the mask uses the
inherited Mask.__call__, key_offsets gives the inclusive ends relative
to each query. None leaves an end open. For a three-token causal window

    key_offsets = (-2, 0)     history = 3     lookahead = 0
    query 4 reads keys 2, 3, 4
    query 5 reads keys    3, 4, 5
    together they need [2, 6) in tokens, or [1, 3) in tiles

Round the two ends out to tile boundaries. Here tile_number(position)
is just position. For square tiles, square_bounds() rounds the window
size once while tracing. In the reverse direction (-2, 0) becomes
(0, 2). Each key can contribute to its own query and the next two.

Which visits need a mask?

For square tiles with no padding, a full mask needs no comparisons.
A causal mask needs comparisons only on the diagonal. Read each row
from left to right. A dot skips the tile, F is fully visible, and M
checks the mask for each pair.

    forward or dQ              dK and dV
          K0 K1 K2                 Q0 Q1 Q2
       Q0  M  .  .              K0  M  F  F
       Q1  F  M  .              K1  .  M  F
       Q2  F  F  M              K2  .  .  M

In reduce_tiles(), lookahead == 0 puts the diagonal last. After
transposing, history == 1 puts it first. When one query tile spans two
key tiles, the forward pass can visit those keys in pairs. The final
pair in a causal row crosses the diagonal.

           K0 K1 K2 K3 K4 K5
        Q0  M  M  .  .  .  .
        Q1  F  F  M  M  .  .
        Q2  F  F  F  F  M  M

These shortcuts apply only when dense_interior is true and padding is
absent. Windows, arbitrary masks and padded batches check every tile.
For a growing causal prefix, query_tile() assigns Q2 first because it
has the most work. This changes the order of rows, never their keys.

How does prefetch use the list?

The Mosaic kernels start the first transfer only when start < stop.
Two buffers alternate by loop position, even when tile numbers skip.

    query tile 1 above     read now        prefetch
    before the loop        -               tile 0 into slot 0
    position 0             tile 0, slot 0  tile 2 into slot 1
    position 1             tile 2, slot 1  -

    slot = (position - start) & 1          0, 1, 0, 1, ...
    next = 1 - slot                         1, 0, 1, 0, ...

Zero visits mean no transfer. One visit reads slot 0 without a
prefetch. For longer lists, fetch the next tile only if position + 1
is below stop. reduce_tiles() can tell the kernel this in advance for
a fully visible interior followed by one final tile.

Padding is separate. Forward packs 32 key flags into one integer per
batch item, earliest key in bit 0. Key 35 uses word 1, bit 3. Shifting
that bit down and masking with 1 gives 0 for padding or 1 for a real
token. Backward reads the same flags without packing.

What gets cached?

    mask, length, global head count, square size
        -> _nonempty_tiles    up to 16 tables of nonempty squares
        -> _for_heads         up to 32 plans by tile shape and direction
        -> TileList.new       attach the first local head for this shard

For a custom mask, use squares of side gcd(64, rows, columns). Evaluate
the mask in chunks targeting at most 4 MiB of booleans and reduce each
square to one bit of information on device. Only the small table comes
back to the host. Combine adjacent squares with any() for larger tiles.
Forward and both gradient passes can reuse that table.

Both caches live in the tracing process. JAX embeds the resulting
offsets and indices in the program. A shard adds its first global head
to each local head number. Changing the batch's padding flags does not
rebuild the lists or cache any keys, values or attention scores.
"""

from dataclasses import dataclass, replace
from functools import lru_cache, partial
from math import gcd
from typing import Any, cast

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from ...mask import Mask
from ..base import QueryHeads


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TileList:
    """Store nonempty tiles in order, with one range per head and row.

    A contiguous window needs no arrays. History includes the current
    key and lookahead counts later keys. For other masks the offsets
    point into a flat list of tile numbers. A row with no readable keys
    has equal start and end offsets.
    """

    length: int = jax.tree.static()
    rows: int = jax.tree.static()
    columns: int = jax.tree.static()
    history: int | None = jax.tree.static(default=None)
    lookahead: int | None = jax.tree.static(default=None)
    offsets: Any = None
    indices: Any = None
    first_head: Any = None
    dense_interior: bool = jax.tree.static(default=False)

    def _global_head(self, head: jax.Array) -> jax.Array:
        return head if self.first_head is None else head + self.first_head[()]

    def bounds(self, head: jax.Array, row: jax.Array) -> tuple[Any, Any]:
        """Locate the tiles to visit for a block of rows.

        Args:
            head: Device-local query head index.
            row: First token index in this block.

        Returns:
            Start and exclusive stop positions in the traversal order.
        """
        if self.offsets is not None:
            tile = lax.div(row, jnp.int32(self.rows))
            head = self._global_head(head)
            return self.offsets[head, tile], self.offsets[head, tile + 1]

        # Round the first and last readable tokens out to whole tiles.
        start: Any = jnp.int32(0)
        stop: Any = self.length // self.columns
        if self.lookahead is not None:
            end = row + self.rows
            if self.lookahead:
                end = jnp.minimum(end + self.lookahead, self.length)
            stop = lax.div(end + self.columns - 1, jnp.int32(self.columns))
        if self.history is not None:
            earliest = jnp.maximum(row + 1 - self.history, 0)
            start = lax.div(earliest, jnp.int32(self.columns))
        return start, stop

    def square_bounds(self, head: jax.Array, tile: jax.Array) -> tuple[Any, Any]:
        """Find the range for a square tile without dividing token indices.

        Args:
            head: Device-local query head index.
            tile: Row tile index, starting at zero.

        Returns:
            Start and exclusive stop positions for the gradient loop.
        """
        if self.offsets is not None:
            head = self._global_head(head)
            return self.offsets[head, tile], self.offsets[head, tile + 1]
        start: Any = 0
        stop: Any = self.length // self.columns
        if self.lookahead is not None:
            if self.lookahead:
                later = (self.lookahead + self.columns - 1) // self.columns
                stop = jnp.minimum(stop, tile + 1 + later)
            else:
                stop = tile + 1
        if self.history is not None:
            earlier = (self.history - 1 + self.columns - 1) // self.columns
            start = jnp.maximum(0, tile - earlier) if earlier else tile
        return start, stop

    def reduce_tiles(
        self, padding: Any, start: Any, stop: Any, visit: Any, state: Any
    ) -> Any:
        """Visit visible tiles and skip masking fully visible interiors.

        Args:
            padding: Optional flags marking real keys.
            start: First loop position.
            stop: Exclusive end of the loop.
            visit: Updates the running result for a single tile.
            state: Initial result before visiting any tiles.

        Returns:
            The final result, unchanged for an empty range.
        """
        if padding is not None or not self.dense_interior:
            return lax.fori_loop(start, stop, visit, state)
        if self.history == 1:
            state = visit(start, state)
            return lax.fori_loop(start + 1, stop, partial(visit, masked=False), state)
        interior = partial(visit, masked=False, prefetch=True)
        if self.rows == 2 * self.columns:
            # Both buffer slots are known at compile time within a pair.
            def visit_pair(pair: jax.Array, result: Any) -> Any:
                result = interior(pair * 2, result)
                return interior(pair * 2 + 1, result)

            state = lax.fori_loop(0, stop // 2 - 1, visit_pair, state)
            diagonal = self.lookahead == 0
            state = visit(stop - 2, state, masked=diagonal, prefetch=True)
            return visit(stop - 1, state, masked=diagonal, prefetch=False)

        state = lax.fori_loop(start, stop - 1, interior, state)
        return visit(stop - 1, state, masked=self.lookahead == 0, prefetch=False)

    def query_tile(self, block: jax.Array) -> jax.Array:
        """Schedule the longest causal prefixes first.

        Args:
            block: Zero-based block index in launch order.

        Returns:
            Query tile index in sequence order.
        """
        if self.history is None and self.lookahead is not None:
            return self.length // self.rows - 1 - block
        return block

    def tile_number(self, position: jax.Array) -> jax.Array:
        """Locate a tile in the original sequence.

        Args:
            position: Loop position between the bounds for this row.

        Returns:
            The original tile index, including any skipped tiles.
        """
        return (
            position
            if self.indices is None
            else cast(jax.Array, self.indices[position])
        )

    def visibility(
        self,
        mask: Mask,
        i: jax.Array,
        j: jax.Array,
        head: jax.Array,
        valid: jax.Array,
    ) -> jax.Array:
        """Check which pairs in this tile are readable.

        Args:
            mask: The layer's query-key mask.
            i: Query indices including padding.
            j: Key indices including padding.
            head: Device-local query head index.
            valid: Boolean flags. False hides a padded key.

        Returns:
            A boolean tile. True allows a query to read that key.
        """
        visible = valid & mask(i, j, head=self._global_head(head))
        return jnp.broadcast_to(visible, jnp.broadcast_shapes(i.shape, j.shape))

    @staticmethod
    def new(
        mask: Mask,
        length: int,
        heads: int | QueryHeads,
        rows: int,
        columns: int,
        *,
        transpose: bool = False,
        pair_columns: bool = False,
    ) -> "TileList":
        """Build or reuse a traversal for a static mask.

        Args:
            mask: The layer's query-key mask.
            length: Tokens per sequence.
            heads: Global head count or this device's QueryHeads.
            rows: Fixed tokens in each tile.
            columns: Streamed tokens in each tile.
            transpose: Set True for the key and value gradient pass.
            pair_columns: Visit pairs when a row spans two column tiles.

        Returns:
            A shared list of nonempty tiles with the local head offset.
        """
        if isinstance(heads, int):
            heads = QueryHeads(heads)
        plan = TileList._for_heads(
            mask,
            length,
            heads.count,
            rows,
            columns,
            transpose=transpose,
            pair_columns=pair_columns,
        )
        if heads.first is None or type(mask).__call__ is Mask.__call__:
            return plan
        return replace(plan, first_head=heads.first)

    @staticmethod
    @lru_cache(maxsize=32)
    def _for_heads(
        mask: Mask,
        length: int,
        heads: int,
        rows: int,
        columns: int,
        *,
        transpose: bool = False,
        pair_columns: bool = False,
    ) -> "TileList":
        """Build static fetch lists. JAX embeds the arrays in the compiled program.

        Forward and dQ traverse keys. dK and dV traverse the transpose of
        the same pattern. An overridden predicate can introduce holes even
        in a subclass of a window mask, so only use bounds for the inherited
        predicate.
        """
        if type(mask).__call__ is Mask.__call__:
            first, last = mask.key_offsets
            if (first is None or first <= 0) and (last is None or last >= 0):
                paired = (
                    pair_columns
                    and not transpose
                    and rows == 2 * columns
                    and length % rows == 0
                )
                dense_interior = (
                    (rows == columns or paired) and first is None and last in (None, 0)
                )
                if transpose:
                    first, last = (
                        -last if last is not None else None,
                        -first if first is not None else None,
                    )
                history = None if first is None else 1 - first
                return TileList(
                    length, rows, columns, history, last, dense_interior=dense_interior
                )

        size = gcd(64, rows, columns)
        visible = TileList._nonempty_tiles(mask, length, heads, size)
        if transpose:
            visible = visible.swapaxes(1, 2)
        blocks = visible.reshape(
            heads, length // rows, rows // size, length // columns, columns // size
        )
        active = blocks.any(axis=(2, 4))
        if active.all():
            return TileList(length, rows, columns)
        # Each row ends at the next row's start. Repeat the last offset at
        # each head boundary so kernels can index both by (head, row).
        offsets = np.zeros((heads, length // rows + 1), np.int32)
        offsets[:, 1:] = active.sum(axis=2)
        np.cumsum(offsets, out=offsets.reshape(-1))
        indices = np.nonzero(active)[2].astype(np.int32)
        # A wholly empty mask still needs a nonempty Pallas buffer.
        if indices.size == 0:
            indices = np.zeros(1, np.int32)
        return TileList(
            length,
            rows,
            columns,
            offsets=offsets,
            indices=indices,
        )

    @staticmethod
    @lru_cache(maxsize=16)
    def _nonempty_tiles(
        mask: Mask, length: int, heads: int, size: int
    ) -> np.ndarray[Any, Any]:
        """Find square tiles containing at least one visible key before padding."""
        # Evaluate up to 4 MiB of boolean entries at a time. Keep the
        # reduction on device and transfer only the small table of flags.
        tiles = length // size
        chunk = gcd(tiles, max(1, (4 << 20) // (length * size)))
        chunks_per_head = tiles // chunk

        def check_visibility(index: jax.Array) -> jax.Array:
            head = index // chunks_per_head
            start = (index % chunks_per_head) * chunk * size
            i = start + jnp.arange(chunk * size, dtype=jnp.int32)
            j = jnp.arange(length, dtype=jnp.int32)
            visible = mask(i[:, None], j[None, :], head=head)
            table = jnp.broadcast_to(visible, (i.size, j.size))
            blocks = table.reshape(chunk, size, tiles, size)
            return blocks.any((1, 3))

        # The plan describes all heads. A shard_map's local mesh cannot
        # partition these compile-time constants, even on the first trace.
        with (
            jax.ensure_compile_time_eval(),
            jax.sharding.use_abstract_mesh(jax.sharding.AbstractMesh((), ())),
        ):
            indices = jnp.arange(heads * chunks_per_head, dtype=jnp.int32)
            return np.asarray(lax.map(check_visibility, indices)).reshape(
                heads, tiles, tiles
            )
