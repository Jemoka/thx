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
        -> tile_counts       up to 16 tables of visible pair counts
        -> for_all_heads     up to 32 plans by tile shape and direction
        -> TileList.new       attach the first local head for this shard

For a custom mask, use squares of side gcd(64, rows, columns). Evaluate
the mask in chunks targeting at most 4 MiB of booleans and reduce each
square to a count on device. Add counts for larger tiles. A tile can
only bypass the mask if its count matches its area.
Forward and both gradient passes can reuse that table.

Both caches live in the tracing process. JAX embeds the resulting
offsets and indices in the program. A shard adds its first global head
to each local head number. Padding is an input to the compiled program.
Without a score modifier, padded() removes wholly padded key tiles from
the candidate lists on every call. A key tile that owns dK and dV can
skip all query visits if every key is padding. No batch data is cached.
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
from .padding import key_tile_counts, partition_tiles


#### public classes ####


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TileList:
    """Store nonempty tiles in order, with one range per head and row.

    A contiguous window needs no arrays. History includes the current
    key and lookahead counts later keys. For other masks the offsets
    point into a flat list of tile numbers. A row with no readable keys
    has equal start and end offsets.

    Attributes:
        length: Tokens in one sequence.
        rows: Tokens held fixed while visiting a row of tiles.
        columns: Tokens fetched in each visit. Forward fetches keys.
            The key and value gradient pass fetches queries.
        history: Maximum number of tokens to read up to and including
            the current token. None leaves the lower bound open.
        lookahead: How many later tokens are visible. None leaves the
            upper bound open.
        offsets: Start and end positions in indices for each head and
            tile row. Adjacent rows share an endpoint. None means the
            loop can compute its bounds directly.
        indices: Column tile numbers in visit order, or None when the
            position in the loop is already the column tile number.
        first_head: Global number of this device's first query head.
            None means local and global indices agree.
        dense_interior: Whether the loop can skip mask checks away from
            the diagonal when the batch has no padding.
        block_aligned: Whether every tile in the explicit list is fully
            visible. Only such lists can omit per-token mask checks.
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
    block_aligned: bool = jax.tree.static(default=False)

    #### public methods ####

    def global_head_index(self, head: jax.Array) -> jax.Array:
        """Translate a query head number on this device to its number in the model.

        Args:
            head: Zero-based index among the query heads on this device.

        Returns:
            The head index used by the mask. If this device owns heads
            4 through 7, its local head 1 corresponds to global head 5.
        """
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
            head = self.global_head_index(head)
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
            head = self.global_head_index(head)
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

    def padded(
        self, padding_mask: jax.Array, local_heads: int, *, transpose: bool = False
    ) -> "TileList":
        """Drop visits to key tiles made entirely of padding.

        Forward and dQ compact each row's candidate keys in order. For
        dK and dV the key tile stays fixed, so one flag can skip the
        entire list of queries without changing any indices.

        Args:
            padding_mask: A [batch, tokens] array. False hides a key.
            local_heads: Number of query heads assigned to this device.
            transpose: True for a list of queries per key tile.

        Returns:
            A plan for this batch. A contiguous window shares its lists
            across heads. An explicit mask keeps a list per local head.
        """
        keys = self.rows if transpose else self.columns
        valid = key_tile_counts(padding_mask, keys)
        if transpose:
            return PaddedTileList(
                **vars(self), valid_keys=(valid > 0).astype(jnp.int32)
            )

        if self.offsets is None:
            # Round the two ends out to whole tiles, just as in bounds().
            row = np.arange(0, self.length, self.rows, dtype=np.int32)[None, :]
            start = np.zeros_like(row)
            end = np.full_like(row, self.length)
            if self.history is not None:
                start = np.maximum(row + 1 - self.history, 0) // keys
            if self.lookahead is not None:
                end = np.minimum(row + self.rows + self.lookahead, self.length)
            counts = (end + keys - 1) // keys - start
        else:
            start = self.offsets[:, :-1]
            counts = np.diff(self.offsets, axis=1)

        slots = np.arange(max(1, counts.max()), dtype=np.int32)
        active = slots < counts[..., None]
        columns = start[..., None] + slots
        if self.indices is not None:
            columns = self.indices[np.where(active, columns, 0)]
        candidates = jnp.asarray(np.where(active, columns + 1, 0))
        if self.first_head is not None and self.offsets is not None:
            candidates = lax.dynamic_slice_in_dim(
                candidates, self.first_head, local_heads
            )
        remaining, indices = partition_tiles(candidates, valid)
        plan = replace(self, offsets=None, indices=indices.reshape(-1))
        return PaddedTileList(**vars(plan), visit_counts=remaining)

    def batch_bounds(
        self,
        batch: jax.Array,
        head: jax.Array,
        tile: jax.Array,
        row: jax.Array | None = None,
    ) -> tuple[Any, Any]:
        """Locate the range of visits for a row in this batch item.

        Args:
            batch: Device-local example number.
            head: Device-local query head number.
            tile: Row tile index.
            row: First token of the row for a rectangular tile. Leave
                this out for a square tile.

        Returns:
            Start and exclusive stop positions for tile_number(). They
            are equal when the row has no visits.
        """
        if row is None:
            return self.square_bounds(head, tile)
        return self.bounds(head, row)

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
                """Process two successive column tiles using alternate buffers."""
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
        visible = valid & mask(i, j, head=self.global_head_index(head))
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
        plan = TileList.for_all_heads(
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
    def for_all_heads(
        mask: Mask,
        length: int,
        heads: int,
        rows: int,
        columns: int,
        *,
        transpose: bool = False,
        pair_columns: bool = False,
    ) -> "TileList":
        """Find the nonempty attention tiles for every head in the model.

        A sliding window gives a contiguous range of tiles. A custom mask
        can leave gaps, so this method counts visible query-key pairs and
        records only the tiles that contain at least one. Devices reuse the
        same cached plan and select their own heads in TileList.new().

        Args:
            mask: Rule for which keys each query can read, before padding.
            length: Tokens per sequence. Must divide evenly into both
                row and column tiles.
            heads: Total number of query heads across devices.
            rows: Number of tokens held fixed during a row of visits.
            columns: Number of tokens fetched in each visit.
            transpose: If True, hold keys fixed and visit queries to
                compute key and value gradients.
            pair_columns: Allow two adjacent key tiles to share a loop
                iteration when a query tile spans twice as many tokens.

        Returns:
            A cached plan with global head indices. It stores either
            window bounds or the offsets and indices of nonempty tiles.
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

        counts = TileList.rectangle_counts(
            mask, length, heads, rows, columns, transpose
        )
        active = counts > 0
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
            block_aligned=bool((counts[active] == rows * columns).all()),
        )

    @staticmethod
    def rectangle_counts(
        mask: Mask, length: int, heads: int, rows: int, columns: int, transpose: bool
    ) -> np.ndarray[Any, Any]:
        """Count visible pairs in the rectangles visited by a kernel.

        The forward and gradient kernels often choose different tile
        shapes. Summing the same small squares lets them share the work
        of evaluating the mask.

        Args:
            mask: Visibility rule before batch padding.
            length: Tokens per sequence, divisible by both tile dimensions.
            heads: Total query heads across devices.
            rows: Number of tokens held fixed in each row of visits.
            columns: Number of tokens fetched per visit.
            transpose: If True, hold keys fixed and visit query tiles.

        Returns:
            Counts shaped [heads, row tiles, column tiles]. A count of
            zero skips the tile. A count of rows times columns lets the
            kernel use every pair without checking the mask.
        """
        size = gcd(64, rows, columns)
        visible = TileList.tile_counts(mask, length, heads, size)
        if transpose:
            visible = visible.swapaxes(1, 2)
        blocks = visible.reshape(
            heads, length // rows, rows // size, length // columns, columns // size
        )
        return np.asarray(blocks.sum(axis=(2, 4)))

    @staticmethod
    @lru_cache(maxsize=16)
    def tile_counts(
        mask: Mask, length: int, heads: int, size: int
    ) -> np.ndarray[Any, Any]:
        """Count how many query-key pairs a mask allows in each square tile.

        For a tile of side 64, a count of zero means the kernel can skip
        the tile. A count of 4,096 means every pair is visible. Any other
        count means individual pairs still need a mask check. The counts
        are cached before padding so different batches can reuse them.

        Args:
            mask: Rule for deciding which keys a query may read.
            length: Number of queries and keys in each sequence.
            heads: Total number of query heads across devices.
            size: Tokens on each side of a tile. Must divide length.

        Returns:
            A NumPy array of integer counts shaped
            [heads, length / size, length / size]. The last two axes
            index query tiles and key tiles, respectively.
        """
        # Evaluate up to 4 MiB of boolean entries at a time. Keep the
        # reduction on device and transfer only the small table of counts.
        tiles = length // size
        chunk = gcd(tiles, max(1, (4 << 20) // (length * size)))
        chunks_per_head = tiles // chunk

        def check_visibility(index: jax.Array) -> jax.Array:
            """Count visible pairs for a chunk of query tiles on one head."""
            head = index // chunks_per_head
            start = (index % chunks_per_head) * chunk * size
            i = start + jnp.arange(chunk * size, dtype=jnp.int32)
            j = jnp.arange(length, dtype=jnp.int32)
            visible = mask(i[:, None], j[None, :], head=head)
            table = jnp.broadcast_to(visible, (i.size, j.size))
            blocks = table.reshape(chunk, size, tiles, size)
            return blocks.astype(jnp.bool_).sum((1, 3), dtype=jnp.int32)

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


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PaddedTileList(TileList):
    """Keep the batch's visit counts separate from the cached structural mask.

    Attributes:
        visit_counts: Number of nonempty key tiles per example, head
            and row after padding. The corresponding lists in indices
            have a fixed capacity so the next batch can reuse the program.
        valid_keys: One integer per example and key tile for dK and dV.
            Zero means every key in the tile is padding.
    """

    visit_counts: Any = None
    valid_keys: Any = None

    #### public methods ####

    def batch_bounds(
        self,
        batch: jax.Array,
        head: jax.Array,
        tile: jax.Array,
        row: jax.Array | None = None,
    ) -> tuple[Any, Any]:
        """Skip the keys excluded by this batch item's padding flags.

        Args:
            batch: Device-local example number.
            head: Device-local query head number.
            tile: Row tile index.
            row: First token of the row for a rectangular tile. Leave
                this out for a square tile.

        Returns:
            Start and exclusive stop positions for tile_number(). They
            are equal when the row has no visits.
        """
        if self.visit_counts is not None:
            batch_size, heads, rows = self.visit_counts.shape
            capacity = self.indices.shape[0] // (batch_size * heads * rows)
            h = 0 if heads == 1 else head
            first = ((batch * heads + h) * rows + tile) * capacity
            return first, first + self.visit_counts[batch, h, tile]

        start, stop = super().batch_bounds(batch, head, tile, row)
        if self.valid_keys is not None:
            # Triton needs identical types for the static start and the
            # batch-dependent end of the gradient loop.
            start = jnp.int32(start)
            stop = start + self.valid_keys[batch, tile] * (jnp.int32(stop) - start)
        return start, stop


#### public functions ####


def pack_key_bits(flags: jax.Array) -> jax.Array:
    """Store the visibility of 32 consecutive keys in each integer.

    Args:
        flags: An array of boolean flags. The last axis indexes keys
            and must have a length divisible by 32.

    Returns:
        Int32 words with the same leading axes. The least significant
        bit of each word describes the first key in its group.
    """
    flags = flags.reshape(*flags.shape[:-1], -1, 32).astype(jnp.int32)
    return jnp.sum(flags << jnp.arange(32), axis=-1, dtype=jnp.int32)
