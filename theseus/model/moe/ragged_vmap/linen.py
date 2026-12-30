"""Apply a Linen module to each token with its expert's variables.

Here the first two tokens use the first expert's weights and the last
three use the second expert's. Dense sees one four-element vector at a
time. The map keeps the five answers in the original order.

from flax import linen as nn
import jax
import jax.numpy as jnp
from theseus.model.moe.ragged_vmap import Group
from theseus.model.moe.ragged_vmap.linen import ragged_vmap

Project = ragged_vmap(
    nn.Dense,
    variable_axes={"params": Group(0)},
    split_rngs={"params": True},
)
project = Project(features=8)
x = jnp.ones((5, 4))
sizes = jnp.array([2, 3])
variables = project.init(jax.random.key(0), x, group_sizes=sizes)
y = project.apply(variables, x, group_sizes=sizes)  # [5, 8]
"""

from collections.abc import Callable, Hashable, Mapping
from math import prod
from typing import Any, TypeVar, cast

import flax.linen as nn
from flax.core import lift, meta
from flax.linen.transforms import lift_transform
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from theseus.model.axes import get_mesh_axes_for
from .protos import Group, Split
from .visitors import axis_index
from .vmap import expand_axes, normalize_axis, map_examples, map_tokens

M = TypeVar("M", bound=nn.Module)


#### logical placement ####


class Placement:
    """Constrain the axes that belong to the map and leave feature axes free."""

    def __init__(self, groups: str | None, batch: str | None, sizes: jax.Array) -> None:
        mesh = jax.sharding.get_abstract_mesh()
        self.batch_ndim = sizes.ndim - 1
        self.groups = get_mesh_axes_for(groups)
        self.batch = get_mesh_axes_for(batch) if sizes.ndim > 1 else ()
        parts = prod(mesh.shape[name] for name in self.groups)
        if sizes.shape[-1] % parts:
            raise ValueError(
                f"Cannot split {sizes.shape[-1]} groups evenly across {parts} devices"
            )
        if self.batch and sizes.shape[0] % prod(
            mesh.shape[name] for name in self.batch
        ):
            self.batch = ()

    def constrain(self, axes: Any, values: Any, *, batched_groups: bool = False) -> Any:
        """Place mapped dimensions of each array in a tree.

        Args:
            axes: Split, Group or None for each subtree.
            values: Arrays with the same tree prefix as `axes`.
            batched_groups: True for outputs with a group axis per example.
                Group inputs and variables share a single group axis across
                all examples.

        Returns:
            The original tree with constraints on its batch and group axes.

        Raises:
            ValueError: A group axis falls outside its array.
        """
        if not self.groups and not self.batch:
            return values

        arrays, tree = jax.tree.flatten(values)
        markers = expand_axes(axes, values)
        for i, (axis, x) in enumerate(zip(markers, arrays, strict=True)):
            if axis is None:
                continue

            # Split inputs have a leading dimension for each example.
            # Group inputs and variables are shared across examples.
            batched = isinstance(axis, Split) or batched_groups
            prefix = self.batch_ndim if batched else 0
            groups = self.groups if isinstance(axis, Group) else ()
            # A mesh axis can split only one dimension of a given array.
            batch = tuple(name for name in self.batch if name not in groups)
            if not groups and not (prefix and batch):
                continue

            spec: list[Any] = [P.UNCONSTRAINED] * x.ndim
            if prefix and batch:
                spec[0] = batch
            if groups:
                spec[prefix + normalize_axis(axis.axis, x.ndim - prefix)] = groups
            arrays[i] = jax.lax.with_sharding_constraint(x, P(*spec))  # type: ignore[no-untyped-call]
        return jax.tree.unflatten(tree, arrays)


#### Linen transformation ####


def ragged_vmap(
    target: type[M],
    *,
    variable_axes: Mapping[str, Group | None],
    split_rngs: Mapping[str, bool],
    in_axes: Any = Split(0),
    out_axes: Any = Split(0),
    axis_size: int | None = None,
    axis_name: Hashable | None = None,
    shard_groups_by: str | None = None,
    shard_batch_by: str | None = None,
    metadata_params: Mapping[str, Any] | None = None,
) -> type[M]:
    """Apply a Linen module to each token with its group's variables.

    Parameter keys initialize one set of weights per group when split.
    The last axis of group_sizes lists groups. Leading axes index examples.
    For counts [B, E], Split(0) takes tokens from [B, T, D]. Group(0)
    weights [E, D, H] are shared across the batch.

    For independent dropout masks, set `split_rngs={"dropout": True}`
    and pass `rngs={"dropout": key}` to `apply`. Each example gets its own
    key. Within each group, token positions determine dropout masks
    independently of earlier groups' sizes. Linen can fall back to the
    params key when a named key is missing. That key is shared by all
    tokens using the same parameters.

    Mutable variables follow the same rules as outputs. A Group update
    runs once per group, even for an empty group. It cannot depend on
    an individual token.

    The map constrains the batch and group dimensions and lets the
    compiler place the individual dots. This requires an automatic mesh
    axis when the other dimensions are left unconstrained.

    Args:
        target: Module class whose call processes one token.
        variable_axes: Use Group(i) to store one set of variables per
            group along axis i, or None to share a collection.
        split_rngs: Whether each group gets its own key for each stream.
            With False, tokens in the same position in different groups
            of one example share a key.
        in_axes: Split, Group or None for each positional input. Shared
            arguments such as a Python boolean pass through unchanged.
        out_axes: How to concatenate, stack or share each result.
        axis_size: Expected number of groups. Defaults to the number of
            entries along the last axis of group_sizes, including empty groups.
        axis_name: Name used by axis_index to find a token within its group.
        shard_groups_by: Logical axis for group variables and group inputs
            and outputs. The group count must divide evenly across its devices.
        shard_batch_by: Logical axis for the first example dimension when
            it divides evenly. If an array has both group and batch axes,
            its group dimension takes precedence on shared mesh axes.
        metadata_params: Options for partitioned variables, such as
            {"partition_name": "n_expert"}.

    Returns:
        A module class that accepts group_sizes as a keyword argument
        during both initialization and application. Other keywords are
        shared by all groups.

    Raises:
        TypeError: A variable collection uses a marker other than Group or None.
        ValueError: The number of groups differs from axis_size or cannot
            be split evenly over the requested devices. Also raised when
            an update depends on a mapped axis absent from its collection.
    """
    collections = tuple(variable_axes)
    axes = tuple(variable_axes.values())
    if any(axis is not None and not isinstance(axis, Group) for axis in axes):
        raise TypeError("A variable collection needs Group(i) or None")
    streams = tuple(split_rngs)
    rng_axes = tuple(Group(0) if split else None for split in split_rngs.values())
    metadata = dict(metadata_params or {})

    def variable_axis(box: meta.AxisMetadata[Any], axis: Group) -> int:
        # Flax inserts a name into the shorter list of axes. Resolve a
        # negative index against the full array first, just like moveaxis.
        positions = {normalize_axis(axis.axis, x.ndim) for x in jax.tree.leaves(box)}
        if len(positions) != 1:
            raise ValueError("A variable's metadata needs a single group axis")
        return positions.pop()

    def transform(fn: Callable[..., Any]) -> Any:
        def inner(
            scope_fn: Callable[..., Any],
            repack_fn: Callable[..., Any],
            variable_groups: Any,
            rng_groups: Any,
            *args: Any,
            group_sizes: jax.Array,
            **kwargs: Any,
        ) -> Any:
            sizes = jnp.asarray(group_sizes)
            if not sizes.ndim or not sizes.shape[-1]:
                raise ValueError("Expected a nonempty group axis in group_sizes")
            groups = sizes.shape[-1]
            batch_shape = sizes.shape[:-1]
            if axis_size is not None and groups != axis_size:
                raise ValueError(f"Expected {axis_size} groups, got {groups}")

            # Each sender counts its own tokens. Splitting these counts by
            # expert here would move them before dispatch reads them.
            placement = Placement(shard_groups_by, shard_batch_by, sizes)

            #### variables and random streams ####

            # A module sees only its own variables and their logical axes.
            values = tuple(
                meta.map_axis_meta(
                    lambda box: box.remove_axis(variable_axis(box, axis), metadata), v
                )
                if axis
                else v
                for v, axis in zip(variable_groups, axes, strict=True)
            )
            values = placement.constrain(axes, values)
            keys = []
            for stream, rng, axis in zip(streams, rng_groups, rng_axes, strict=True):
                shape = () if stream == "params" else batch_shape
                if axis:
                    shape = (*shape, groups)
                if shape:
                    rng = lift.tree_map_rngs(  # type: ignore[no-untyped-call]
                        lambda key: jax.random.split(jax.random.clone(key), shape),  # type: ignore[no-untyped-call]
                        rng,
                    )
                keys.append(rng)

            #### per-token call ####

            # Keep shared inputs out of make_jaxpr so Python flags stay static.
            mapped_args = jax.tree.map(
                lambda axis, x: x if axis is not None else None,
                in_axes,
                args,
                is_leaf=lambda x: x is None,
            )

            def apply(variables: Any, rngs: Any, rows: Any) -> Any:
                inputs = jax.tree.map(
                    lambda axis, x, y: y if axis is not None else x,
                    in_axes,
                    args,
                    rows,
                    is_leaf=lambda x: x is None,
                )
                # Parameter initialization sees the group key. Dropout and
                # other per-token draws also need a position within the group.
                rngs = tuple(
                    rng
                    if stream == "params"
                    else lift.tree_map_rngs(  # type: ignore[no-untyped-call]
                        lambda key: jax.random.fold_in(key, axis_index(axis_name)), rng
                    )
                    for stream, rng in zip(streams, rngs, strict=True)
                )
                scope = scope_fn(variables, rngs)
                output = fn(scope, *inputs, **kwargs)
                return output, repack_fn(scope)

            #### packed execution ####

            def example(counts: jax.Array, rows: Any, rngs: Any) -> Any:
                return map_tokens(
                    apply,
                    counts,
                    (values, rngs, rows),
                    (axes, rng_axes, in_axes),
                    (out_axes, axes),
                    axis_name,
                    (shard_groups_by, shard_batch_by),
                )

            output, updated = map_examples(
                example,
                sizes,
                placement.constrain(in_axes, mapped_args),
                in_axes,
                (out_axes, None),
                (
                    tuple(keys),
                    tuple(None if name == "params" else 0 for name in streams),
                ),
                spmd_axis_name=placement.batch or None,
            )
            output = placement.constrain(out_axes, output, batched_groups=True)
            updated = placement.constrain(axes, updated)
            return output, tuple(
                meta.map_axis_meta(
                    lambda box: box.add_axis(variable_axis(box, axis), metadata), v
                )
                if axis
                else v
                for v, axis in zip(updated, axes, strict=True)
            )

        return lift.pack(
            inner,
            collections,
            collections,
            streams,
            name="ragged_vmap",
            enable_kwargs=True,
        )

    return cast(type[M], lift_transform(transform, target))  # type: ignore[no-untyped-call]
