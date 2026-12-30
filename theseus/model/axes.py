"""
so we can shard easily
"""

from enum import Enum
from math import prod

import jax
from flax.linen.spmd import logical_to_mesh_axes

from theseus.base.axis import BATCH_AXES, Axis, Rule, ShardingPlan


class Axes(Enum):
    BATCH = "batch"
    VOCAB = "vocab"
    N_EMBD = "n_embd"
    N_EMBD_OUT = "n_embd_out"
    N_EMBD_FF = "n_embd_ff"
    N_ATTN = "n_attn"
    N_FORK = "n_fork"
    BLOCK_SIZE = "block_size"
    N_EXPERT = "n_expert"


def get_mesh_axes_for(logical_axis: str | None) -> tuple[str, ...]:
    """Find the mesh axes that still split a logical dimension.

    Args:
        logical_axis: Flax axis name, or None for replicated values.

    Returns:
        Physical axes in rule order, excluding axes owned by an outer shard_map.
    """
    mesh = jax.sharding.get_abstract_mesh()
    if mesh.empty or not logical_axis:
        return ()
    spec = logical_to_mesh_axes((logical_axis,))
    names = spec[0] if spec and spec[0] else ()
    if isinstance(names, str):
        names = (names,)
    return tuple(name for name in names if name not in mesh.manual_axes)


def get_axis_partitions(names: tuple[str | None, ...]) -> dict[str, int]:
    """Return the number of shards along each partitioned dimension of a tensor.

    Example:
        For a [4096, 16384] matrix split into two groups of rows and four
        groups of columns, `get_axis_partitions(("row", "column"))` returns
        `{"row": 2, "column": 4}`.

    Note:
        Resolve dimensions together because multiple logical axes may
        compete for the same physical mesh axis.

    Args:
        names: Logical dimensions of one tensor, in order.

    Returns:
        Only dimensions split across multiple devices. An outer `shard_map`
        has already split its manual axes.
    """
    mesh = jax.sharding.get_abstract_mesh()
    if mesh.empty:
        return {}
    # Resolve all dimensions together so Flax applies rule priority once.
    spec = logical_to_mesh_axes(names)
    partitions = {}
    for name, axes in zip(names, spec or (), strict=True):
        if name is None or not axes:
            continue
        axes = (axes,) if isinstance(axes, str) else axes
        count = prod(mesh.shape[a] for a in axes if a not in mesh.manual_axes)
        if count > 1:
            partitions[name] = count
    return partitions


def get_local_size_for(axis: Axes, size: int) -> int:
    """Return the size of a logical axis on each device.

    Args:
        axis: Logical axis to look up in the active Flax rules.
        size: Dimension length after any split by an outer `shard_map`.

    Returns:
        The size after splitting across the remaining devices. Returns
        `size` if no split applies or the split would be uneven.
    """
    mesh = jax.sharding.get_abstract_mesh()
    devices = prod(mesh.shape[name] for name in get_mesh_axes_for(axis.value))
    return size // devices if size % devices == 0 else size


def model_axis_rules(plan: ShardingPlan) -> tuple[Rule, ...]:
    """Choose how to distribute a model's forward and backward passes.

    Args:
        plan: The model's sharding settings.

    Returns:
        Parameter rules followed by the batch rules. Before dispatch,
        DATA and EXPERT split the batch. When EXPERT already splits the
        experts, only DATA splits the batch. An explicit batch rule wins.
    """
    if Axes.BATCH.value in dict(plan.parameter_rules):
        return plan.parameter_rules
    return (
        *plan.parameter_rules,
        (Axes.BATCH.value, BATCH_AXES),
        (Axes.BATCH.value, Axis.DATA),
    )
