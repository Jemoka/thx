"""Redistribute sharded matrices for independent whole-matrix operations.

We can stack compatible matrices to get a leading dimension that can be
sharded instead of the matrix rows or columns. Each device
then processes complete matrices.
"""

import math
from dataclasses import dataclass
from typing import Any, cast

from flax.core import meta
from flax.linen.spmd import with_logical_constraint
import jax
import jax.numpy as jnp

from theseus.model.axes import get_axis_partitions


@dataclass(frozen=True)
class MatrixGroup:
    """Group compatible matrices for operations that need complete rows and columns.

    Example:
        Given a flat list of momentum-adjusted gradients with Flax axis
        annotations, apply Polar Express independently to each matrix.

            from theseus.training.optimizers.muon import MuonTransform

            for group in MatrixGroup.groups(gradients):
                x = group.stack(gradients)
                updates = MuonTransform.polar_express(x, num_steps=5)
                group.unstack(updates, gradients)

        For 8 [1024, 4096] matrices sharded by column across 4 GPUs, each
        GPU processes 2 whole matrices. `unstack` replaces the list entries
        in place, restoring 8 [1024, 1024] column shards per GPU.
    """

    indices: tuple[int, ...]
    # partitions[i] is the number of shards along batch_axes[i].
    batch_axes: tuple[str, ...] = ()
    partitions: tuple[int, ...] = ()

    @staticmethod
    def _value(leaf: jax.Array | meta.Partitioned[jax.Array]) -> jax.Array:
        # Flax unbox() would apply another sharding constraint.
        return leaf.value if isinstance(leaf, meta.Partitioned) else leaf

    def _constrain_layout(self, stack: jax.Array, leaf: Any) -> jax.Array:
        # When multiple dimensions are sharded, XLA may replicate the entire
        # stack before repartitioning it. This preserves the source layout
        # through the reshape to avoid unnecessary all-gathers.
        if len(self.batch_axes) == 1:
            return stack
        names = leaf.names + (None,) * (leaf.value.ndim - len(leaf.names))
        leading = tuple(
            axis if axis in names[:-2] else None for axis in self.batch_axes
        )
        return cast(jax.Array, with_logical_constraint(stack, (*leading, *names[-2:])))

    @classmethod
    def groups(cls, leaves: list[Any]) -> list["MatrixGroup"]:
        """Group compatible matrices while retaining their original indices.

        Args:
            leaves: Flat list of unmasked arrays with Flax annotations intact.

        Returns:
            Groups that reuse each kernel's sharded axes for whole matrices.
            Unsharded leaves and lone 2D kernels retain their original rank.
        """
        groups: dict[Any, list[int]] = {}
        for i, leaf in enumerate(leaves):
            value = cls._value(leaf)
            if value.ndim >= 2:
                names = leaf.names if isinstance(leaf, meta.Partitioned) else ()
                key = (value.shape[-2:], value.dtype, value.ndim, names)
                groups.setdefault(key, []).append(i)

        result: list[MatrixGroup] = []
        for (_, _, ndim, names), indices in groups.items():
            partitions = get_axis_partitions(names)
            # A lone matrix has no peers to distribute. Let XLA operate on
            # its existing layout instead of padding an entire device group.
            if not partitions or (ndim == 2 and len(indices) == 1):
                result.extend(cls((i,)) for i in indices)
            else:
                result.append(
                    cls(tuple(indices), tuple(partitions), tuple(partitions.values()))
                )
        return result

    def stack(self, leaves: list[Any]) -> jax.Array:
        """Distribute whole matrices over the kernel's existing partitions.

        Args:
            leaves: Flattened kernel or statistic arrays in parameter order.

        Returns:
            A [...batch, rows, columns] array with zero padding at the end.
        """
        if not self.partitions:
            return self._value(leaves[self.indices[0]])
        values = [self._value(leaves[i]) for i in self.indices]
        dims = values[0].shape[-2:]
        x = jnp.concatenate([value.reshape(-1, *dims) for value in values])
        padding = -x.shape[0] % math.prod(self.partitions)
        if padding:
            x = jnp.pad(x, ((0, padding), (0, 0), (0, 0)))
        # Give each split dimension a batch axis. The last also holds
        # any extra matrices assigned to each device.
        x = x.reshape(*self.partitions[:-1], -1, *dims)
        x = self._constrain_layout(x, leaves[self.indices[0]])
        return cast(
            jax.Array, with_logical_constraint(x, (*self.batch_axes, None, None))
        )

    def unstack(self, stack: jax.Array, leaves: list[Any]) -> None:
        """Restore each leaf's shape and logical axes, skipping padded matrices.

        Args:
            stack: Transformed [...batch, rows, columns] array.
            leaves: Flat list whose selected entries are replaced in place.
        """
        if self.partitions:
            # Keep normalization local until the result is redistributed.
            stack = with_logical_constraint(stack, (*self.batch_axes, None, None))
            stack = self._constrain_layout(stack, leaves[self.indices[0]])
        stack = stack.reshape(-1, *stack.shape[-2:])
        offset = 0
        for i in self.indices:
            leaf = leaves[i]
            shape = self._value(leaf).shape
            end = offset + math.prod(shape[:-2])
            value = stack[offset:end].reshape(shape)
            # Factored statistics already carry the axes they retain.
            if isinstance(leaf, meta.Partitioned):
                leaves[i] = leaf.replace_boxed(
                    with_logical_constraint(value, leaf.names)
                )
            else:
                leaves[i] = value
            offset = end
