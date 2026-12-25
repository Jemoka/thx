"""
so we can shard easily
"""

from enum import Enum
from math import prod

import jax
from flax.linen.spmd import logical_to_mesh_axes

from theseus.base.axis import Axis, Rule, ShardingPlan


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
    if mesh.empty:
        return size
    spec = logical_to_mesh_axes((axis.value,))
    if not spec or not spec[0]:
        return size
    names = (spec[0],) if isinstance(spec[0], str) else spec[0]
    devices = prod(mesh.shape[name] for name in names if name not in mesh.manual_axes)
    return size // devices if size % devices == 0 else size


def model_axis_rules(plan: ShardingPlan) -> tuple[Rule, ...]:
    """Choose how to distribute a model's forward and backward passes.

    Args:
        plan: The model's sharding settings.

    Returns:
        Tensor-parallel rules plus a batch rule. By default, replicas
        split the batch. An explicit rule wins, including None for
        replication. Weights and optimizer state use separate rules.
    """
    if Axes.BATCH.value in dict(plan.tp):
        return plan._tp
    return (*plan._tp, (Axes.BATCH.value, Axis.BATCH))
