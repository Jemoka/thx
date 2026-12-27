"""Group repeated token gradients after sorting by vocabulary row."""

from typing import Any
import jax
import jax.numpy as jnp

from .embedding import GroupFourEmbedding
from .embedding_hot import ReservedEmbedding


class PlannedEmbedding(GroupFourEmbedding):
    r"""Save sorted IDs and their original positions during the forward pass.

    Grouping repeated token gradients requires their IDs $i_t$ in sorted order. That
    order is already known from the inputs. While reading the embedding table, this rule
    computes and saves $p$, the original positions in sorted order.

    $$
    i_{p(0)}\le i_{p(1)}\le\cdots,\qquad
    \Delta W_r=\sum_{j=0}^{3}g_{p(k+j)}.
    $$

    During backpropagation, if four IDs starting at sorted position $k$ equal $r$, their
    gradients $g$ contribute one sum to row $r$. The backward pass avoids sorting but the
    forward pass must retain both the sorted IDs and their original positions.

    References:
        [FBTriton](https://pytorch.org/blog/modernizing-table-batched-embeddings-with-fbtriton/)
        describes grouping embedding updates by row and treating runs
        of different lengths separately.
    """

    @classmethod
    def _prepare(cls, table: jax.Array, ids: jax.Array) -> tuple[jax.Array, Any]:
        """Save the permutation for backpropagation."""
        return jnp.take(table, ids, axis=0), cls._sort(ids)

    @classmethod
    def _accumulate(cls, table: jax.Array, ids: Any, rows: jax.Array) -> jax.Array:
        """Reuse the forward permutation to sort gradients."""
        keys, order = ids
        return cls._groups(table, keys, rows[order])


class OrderedEmbedding(PlannedEmbedding):
    r"""Read rows in sorted order, then restore the original token order.

    Reading an embedding table $W$ in token order can separate requests for the same row.
    During training this rule sorts the IDs $i_t$ first. The index $p(k)$ gives the
    original position of sorted token $k$.

    $$
    Z_k=W_{i_{p(k)}},\qquad Y_{p(k)}=Z_k.
    $$

    Consecutive reads into $Z$ may reuse cached rows. The rule puts those vectors back in
    token order in $Y$. The backward pass reuses $p$ to combine groups of four gradients
    with the same ID. Sorting and restoring the original order add work.

    References:
        [cuEmbed](https://developer.nvidia.com/blog/accelerating-embedding-lookups-with-cuembed/)
        explains cache reuse under skewed token frequencies.
    """

    @classmethod
    def _prepare(cls, table: jax.Array, ids: jax.Array) -> tuple[jax.Array, Any]:
        """Save the same permutation used for the sorted lookup."""
        keys, order = cls._sort(ids)
        rows = jnp.take(table, keys, axis=0)
        restored = jnp.empty_like(rows).at[order].set(rows, unique_indices=True)
        return restored.reshape(*ids.shape, table.shape[1]), (keys, order)


class PackedEmbedding(GroupFourEmbedding):
    r"""Pack each token ID and position into one integer for sorting.

    Sorting tokens by row usually requires carrying each token's original position along
    with its ID. This rule packs both into one integer $k_t$. Here $N$ is the number of
    tokens, $t$ is the zero-based position and $i_t$ is the row number.

    $$
    k_t=N i_t+t,\qquad i_t=\lfloor k_t/N\rfloor,\qquad t=k_t\bmod N.
    $$

    JAX sorts one integer per token. Division and remainder recover the row and the
    position of its gradient, so the backward pass can combine four adjacent gradients
    when their IDs match. If a packed key could overflow, the rule sorts IDs and
    positions together.

    References:
        [MoEBlaze](https://proceedings.mlsys.org/paper_files/paper/2026/hash/9032e5c9ec394ce768a2fa9bdc56af6c-Abstract-Conference.html)
        examines the memory cost of intermediate token routing buffers.
        That motivated this embedding variant.
    """

    @classmethod
    def _accumulate(
        cls, table: jax.Array, ids: jax.Array, rows: jax.Array
    ) -> jax.Array:
        """Use separate sort keys if the largest packed key could overflow."""
        if (table.shape[0] + 1) * ids.size > 2**31:
            return super()._accumulate(table, ids, rows)
        keys = jax.lax.sort(
            ids.ravel() * ids.size + jnp.arange(ids.size), is_stable=False
        )
        return cls._groups(table, keys // ids.size, rows[keys % ids.size])


class ScanEmbedding(GroupFourEmbedding):
    r"""Sum each run of equal IDs with a parallel prefix scan.

    Many occurrences of a popular token can write to the same row. Sorting IDs $i_t$
    alongside their gradients $g_t$ puts each token's contributions next to one another.
    A running sum $s_t$ restarts whenever the ID changes.

    $$
    s_t=\begin{cases}
    g_t & t=0\ \text{or}\ i_t\ne i_{t-1},\\
    s_{t-1}+g_t & \text{otherwise}.
    \end{cases}
    $$

    The final sum for each ID contains that row's entire gradient, so only one write is
    needed. JAX computes these running sums in parallel, which takes extra space for
    intermediate values.

    References:
        [RecD](https://proceedings.mlsys.org/paper_files/paper/2023/file/f9b15fec25182f2d70af68a39546d60e-Paper-mlsys2023.pdf)
        removes duplicate recommendation features. This rule
        combines duplicate contributions during backpropagation.
    """

    @staticmethod
    def _groups(table: jax.Array, keys: jax.Array, rows: jax.Array) -> jax.Array:
        """Keep only the final prefix sum for each distinct token."""

        def combine(a: Any, b: Any) -> Any:
            """Restart the sum when the row number changes."""
            left, x = a
            right, y = b
            return right, jnp.where((left == right)[..., None], x + y, y)

        _, prefix = jax.lax.associative_scan(
            combine, (keys, rows.astype(jnp.result_type(rows.dtype, jnp.float32)))
        )
        last = keys != jnp.roll(keys, -1).at[-1].set(-1)
        return table.at[jnp.where(last, keys, table.shape[0])].set(
            prefix.astype(rows.dtype), mode="drop"
        )


class LeaderEmbedding(GroupFourEmbedding):
    r"""Initialize each token from its first sorted occurrence.

    After sorting by token ID, all occurrences of row $r$ sit together. Suppose they
    begin at position $a$ and end at $b$, with gradients $g_t$ in sorted order.

    $$
    \nabla W_r=g_a+\sum_{t=a+1}^{b}g_t.
    $$

    The first gradient initializes the row directly, saving one addition. Later
    occurrences add to that value. Comparing neighboring IDs finds the first position for
    every row without storing a counter per vocabulary entry. Sorting the IDs is the main
    extra work.

    References:
        [FBTriton](https://pytorch.org/blog/modernizing-table-batched-embeddings-with-fbtriton/)
        describes grouping embedding updates by row and treating runs
        of different lengths separately.
    """

    @staticmethod
    def _groups(table: jax.Array, keys: jax.Array, rows: jax.Array) -> jax.Array:
        """Write one gradient per run and add the remaining gradients."""
        size = table.shape[0]
        first = keys != jnp.roll(keys, 1).at[0].set(-1)
        table = table.at[jnp.where(first, keys, size)].set(rows, mode="drop")
        return table.at[jnp.where(first, size, keys)].add(rows, mode="drop")


class WindowEmbedding(GroupFourEmbedding):
    r"""Sum equal tokens in windows of eight sorted rows.

    This rule sorts tokens by ID and examines eight consecutive positions at a time.
    Within each group $Q$, it compares each ID $i_t$ with all eight IDs. A match
    contributes the gradient $g_t$ to the sum for that row $r$.

    $$
    \Delta W_r=\sum_{t\in Q}[i_t=r]g_t.
    $$

    The first occurrence of each ID writes the sum. For example, three copies of one ID
    and five of another require just two writes. The comparisons still cost work when all
    eight IDs differ.

    References:
        [RecD](https://proceedings.mlsys.org/paper_files/paper/2023/file/f9b15fec25182f2d70af68a39546d60e-Paper-mlsys2023.pdf)
        removes duplicate recommendation features. This rule
        combines duplicate contributions during backpropagation.
    """

    @classmethod
    def _groups(cls, table: jax.Array, keys: jax.Array, rows: jax.Array) -> jax.Array:
        """Give each distinct ID in a window one output slot."""
        size = table.shape[0]
        tail = (-keys.size) % 8
        ids = jnp.pad(keys, (0, tail), constant_values=size).reshape(-1, 8)
        values = jnp.pad(rows, ((0, tail), (0, 0))).reshape(-1, 8, rows.shape[-1])
        first = ids != jnp.roll(ids, 1, axis=1).at[:, 0].set(-1)
        active = first[:, :, None] & (ids[:, :, None] == ids[:, None, :])
        dest = jnp.where(first, ids, size)
        dtype = jnp.result_type(rows.dtype, jnp.float32)
        if cls is WindowMatmulEmbedding:
            sums = jnp.matmul(
                active.astype(rows.dtype), values, preferred_element_type=dtype
            )
            return jax.lax.cond(  # type: ignore[no-any-return]
                jnp.isfinite(sums).all(),
                lambda: table.at[dest].add(sums.astype(rows.dtype), mode="drop"),
                lambda: table.at[keys].add(rows, mode="drop"),
            )
        sums = jnp.where(active[..., None], values[:, None, :, :], 0).sum(
            2, dtype=dtype
        )
        return table.at[dest].add(sums.astype(rows.dtype), mode="drop")


class WindowMatmulEmbedding(WindowEmbedding):
    r"""Use a batched matrix product to sum each eight-token window.

    This rule groups sorted tokens eight at a time. Within each group, row $k$ of matrix
    $M$ marks every position $j$ with the same ID $i_j=i_k$. Only the first occurrence of
    an ID gets these marks. All later copies have zero rows.

    $$
    M_{k,j}=[k\text{ is first for }i_k]\,[i_j=i_k],\qquad S=MG.
    $$

    Multiplying by the incoming gradients $G$ gives one sum in $S$ for each distinct ID.
    The small products avoid selecting gradients separately for every feature. If a sum
    contains an infinity or NaN, JAX adds the original gradients directly.

    References:
        [SparseTransX](https://proceedings.mlsys.org/paper_files/paper/2025/file/36e2967f87c3362e37cf988781a887ad-Paper-Conference.pdf)
        uses sparse matrix products for embedding operations. This rule
        uses a small dense membership matrix.
    """


class MergedEmbedding(GroupFourEmbedding):
    r"""Combine homogeneous windows of four in one scatter operation.

    Sorting by ID puts repeated tokens together. Groups of four equal IDs can share one
    update, but mixed groups need individual writes. This rule puts the sum of the four
    gradients $g$ into the first slot of each matching group.

    $$
    (g_0,g_1,g_2,g_3)\longmapsto
    \left(\sum_{j=0}^{3}g_j,0,0,0\right).
    $$

    The other three slots skip their writes. Mixed groups keep their original gradients.
    JAX can then add both kinds of groups to the table in a single operation, at the cost
    of preparing the replacement values.

    References:
        [MoEBlaze](https://proceedings.mlsys.org/paper_files/paper/2026/hash/9032e5c9ec394ce768a2fa9bdc56af6c-Abstract-Conference.html)
        examines the memory cost of intermediate token routing buffers.
        That motivated this embedding variant.
    """

    @staticmethod
    def _groups(table: jax.Array, keys: jax.Array, rows: jax.Array) -> jax.Array:
        """Replace three duplicate updates by out-of-range row numbers."""
        size = table.shape[0]
        tail = (-keys.size) % 4
        ids = jnp.pad(keys, (0, tail), constant_values=size).reshape(-1, 4)
        values = jnp.pad(rows, ((0, tail), (0, 0))).reshape(-1, 4, rows.shape[-1])
        same = ids[:, 0] == ids[:, -1]
        totals = values.sum(
            axis=1, dtype=jnp.result_type(rows.dtype, jnp.float32)
        ).astype(rows.dtype)
        reduced = same[:, None] & (jnp.arange(4) > 0)
        data = values.at[:, 0].set(jnp.where(same[:, None], totals, values[:, 0]))
        return table.at[jnp.where(reduced, size, ids)].add(data, mode="drop")


class ReservedScanEmbedding(ReservedEmbedding):
    r"""Sum the mask row separately and scan the remaining sorted rows.

    If the last row $m$ represents a mask token, it may receive many gradients. This rule
    sums those separately. It sorts the remaining token IDs $i_t$ alongside their
    gradients $g_t$ and computes a running sum $s_t$.

    $$
    s_0=g_0,\qquad s_t=g_t+[i_t=i_{t-1}]s_{t-1}\quad(t>0).
    $$

    The bracket is one when adjacent IDs match. A new ID starts a fresh sum. The backward
    pass writes one final total per ID, including one for $m$. This avoids competing
    writes but needs sorting and space for the running sums.

    References:
        [RecD](https://proceedings.mlsys.org/paper_files/paper/2023/file/f9b15fec25182f2d70af68a39546d60e-Paper-mlsys2023.pdf)
        removes duplicate recommendation features. This rule
        combines duplicate contributions during backpropagation.
    """

    _rest = staticmethod(ScanEmbedding._accumulate)


class ReservedLeaderEmbedding(ReservedEmbedding):
    r"""Sum the mask row separately and seed each remaining sorted run.

    This rule combines all gradients $g_t$ with token ID $i_t=m$ into one update for the
    last row $m$. It sorts the other IDs so that each used row $r$ has an easily
    identified first occurrence $a_r$.

    $$
    \nabla W_m=\sum_{t:i_t=m}g_t,\qquad
    \nabla W_r=g_{a_r}+\sum_{t>a_r:\,i_t=r}g_t.
    $$

    The first gradient initializes each row, saving one addition. Sorting avoids
    allocating a counter per vocabulary row, although later occurrences can still compete
    to update the same row.

    References:
        [FBTriton](https://pytorch.org/blog/modernizing-table-batched-embeddings-with-fbtriton/)
        describes grouping embedding updates by row and treating runs
        of different lengths separately.
    """

    _rest = staticmethod(LeaderEmbedding._accumulate)


class ReservedMatmulEmbedding(ReservedEmbedding):
    r"""Sum the mask row separately and multiply eight-token membership matrices.

    This rule sums the gradients $G_t$ of tokens with ID $i_t=m$ separately, where $m$ is
    the last row. It sorts the other IDs and examines groups $Q$ of eight tokens. Each
    row of $M$ marks the positions that use ID $r$ within the group.

    $$
    \nabla W_m=\sum_{t:i_t=m}G_t,\qquad
    M_{r,t}=[i_t=r]\quad(t\in Q),\qquad \Delta W_r=(MG_Q)_r.
    $$

    Multiplying by the group's gradients $G_Q$ gives one update per distinct ID. This
    avoids repeated writes both for the mask token and within each group. Sorting and
    building the matrices may cost more than they save when most tokens are unique.

    References:
        [SparseTransX](https://proceedings.mlsys.org/paper_files/paper/2025/file/36e2967f87c3362e37cf988781a887ad-Paper-Conference.pdf)
        uses sparse matrix products for embedding operations. This rule
        uses a small dense membership matrix.
    """

    _rest = staticmethod(WindowMatmulEmbedding._accumulate)


class ReservedMergedEmbedding(ReservedEmbedding):
    r"""Sum the mask row separately and scatter the remaining windows once.

    The last row $m$ may receive many gradients $g_t$ from tokens with ID $i_t=m$. This
    rule writes their total once. It sorts the remaining IDs and checks groups $Q$ of
    four positions for a shared row $r$.

    $$
    \nabla W_m=\sum_{t:i_t=m}g_t,\qquad
    \Delta W_r=\sum_{t\in Q}g_t\quad(r\ne m).
    $$

    For a matching group, the first position writes the sum and the other three skip
    their writes. Mixed groups keep their original values. JAX can update both kinds of
    groups in one operation, although the IDs must be sorted first.

    References:
        [MoEBlaze](https://proceedings.mlsys.org/paper_files/paper/2026/hash/9032e5c9ec394ce768a2fa9bdc56af6c-Abstract-Conference.html)
        examines the memory cost of intermediate token routing buffers.
        That motivated this embedding variant.
    """

    _rest = staticmethod(MergedEmbedding._accumulate)
