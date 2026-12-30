"""Apply a function to one token at a time with shared group parameters.

Suppose two groups share a buffer of three rows. The first group gets two
rows and the second gets one. Each group has its own weights.

    sizes = jnp.array([2, 1])
    x = jnp.array([[1.], [2.], [3.]])
    weights = jnp.array([[[10.]], [[100.]]])

    project = ragged_vmap(lambda x, w: x @ w, sizes, (Split(0), Group(0)))
    project(x, weights)  # [[10.], [20.], [300.]]
"""

from collections.abc import Callable, Hashable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend import core

from .engine import Interpreter, Value
from .program import group_sizes as mark_groups
from .protos import Group, Split
from .visitors import VISITORS


#### axis specifications ####


def expand_axes(spec: Any, tree: Any) -> list[Split | Group | None]:
    """Find the axis marker for each input or output array.

    Args:
        spec: A marker or tree of markers. One marker can cover a whole
            subtree. Use None to share every array in that subtree.
        tree: The arguments or results described by the markers.

    Returns:
        One Split, Group or None per leaf, in JAX tree order.

    Raises:
        TypeError: A marker is invalid or its axis is not an integer.
        ValueError: The marker tree does not match the array tree.
    """
    axes = jax.tree.broadcast(spec, tree, is_leaf=lambda x: x is None)
    structure: Any = jax.tree.structure(tree)
    leaves: list[Split | Group | None] = structure.flatten_up_to(axes)
    for marker in leaves:
        if marker is not None and (
            not isinstance(marker, (Split, Group)) or type(marker.axis) is not int
        ):
            raise TypeError(f"Expected Split(i), Group(i) or None, got {marker!r}")
    return leaves


def normalize_axis(index: int, rank: int) -> int:
    """Count an axis from the front of an array.

    Args:
        index: Axis number. Negative indices count from the end.
        rank: Number of dimensions in the array.

    Returns:
        The nonnegative axis number. For a matrix, -1 becomes 1.

    Raises:
        ValueError: The array has no such axis.
    """
    if not -rank <= index < rank:
        raise ValueError(f"Axis {index} is out of range for rank {rank}")
    return index % rank


#### batches ####


def map_examples(
    fn: Callable[..., Any],
    sizes: jax.Array,
    args: Any,
    in_axes: Any,
    out_axes: Any,
    *shared_or_batched: tuple[Any, Any],
    spmd_axis_name: tuple[str, ...] | None = None,
) -> Any:
    """Run a packed computation for each example in a batch.

    Args:
        fn: Function of one example's counts, arguments and extra inputs.
        sizes: Integer counts shaped [..., groups]. Each leading dimension
            indexes examples with their own packed token buffers.
        args: Arguments for the whole batch.
        in_axes: Split inputs have one buffer per example. Group and None
            inputs are shared across examples.
        out_axes: Split and Group results keep the leading batch dimensions.
            None marks a result shared across examples.
        *shared_or_batched: Extra pairs of values and their vmap axes. For
            example, Linen shares parameter keys and batches dropout keys.
        spmd_axis_name: Mesh axes that split the outermost batch dimension.

    Returns:
        The results of fn with the batch dimensions specified by out_axes.

    Raises:
        TypeError: Counts are not integers or an axis marker is invalid.
        ValueError: The group axis is empty or missing, or the counts that
            can be checked on this host are negative or exceed a buffer.
    """
    if not sizes.ndim or not sizes.shape[-1]:
        raise ValueError("Expected a nonempty group axis in group_sizes")
    if not jnp.issubdtype(sizes.dtype, jnp.integer):
        raise TypeError("Group sizes must be integers")

    # A single count may fit in a byte even when the start of the next
    # group does not. Ragged dot forms offsets in the counts' dtype.
    if sizes.dtype.itemsize < jnp.dtype(jnp.int32).itemsize:
        sizes = sizes.astype(jnp.int32)

    batch = sizes.shape[:-1]
    if batch:
        inputs = jax.tree.map(lambda a: 0 if isinstance(a, Split) else None, in_axes)
        outputs = jax.tree.map(lambda a: 0, out_axes)
        axes = tuple(axis for _, axis in shared_or_batched)
        # Only the outermost vmap distributes examples across devices.
        for i in reversed(range(len(batch))):
            fn = jax.vmap(
                fn,
                in_axes=(0, inputs, *axes),
                out_axes=outputs,
                spmd_axis_name=spmd_axis_name if i == 0 else None,
            )

    # Check the counts before vmap traces them, but only when this host
    # can read the whole array. Other hosts may own part of the batch.
    if not isinstance(sizes, jax.core.Tracer) and (
        sizes.is_fully_addressable or sizes.is_fully_replicated
    ):
        counts = np.asarray(sizes)
        if np.any(counts < 0):
            raise ValueError("Group sizes must be nonnegative")
        for x, marker in zip(
            jax.tree.leaves(args), expand_axes(in_axes, args), strict=True
        ):
            if isinstance(marker, Split):
                shape = jnp.shape(x)[len(batch) :]
                if np.any(
                    counts.sum(axis=-1) > shape[normalize_axis(marker.axis, len(shape))]
                ):
                    raise ValueError("Group sizes must fit each example's buffer")
    return fn(sizes, args, *(x for x, _ in shared_or_batched))


#### one packed example ####


def map_tokens(
    fn: Callable[..., Any],
    sizes: jax.Array,
    args: Any,
    in_axes: Any,
    out_axes: Any,
    axis_name: Hashable | None,
    placement: tuple[str | None, str | None] | None,
) -> Any:
    """Trace a function on one token and apply it to one packed example.

    Args:
        fn: Function that sees one token and its group's parameters.
        sizes: Number of consecutive tokens in each group, in buffer order.
        args: Packed tokens, group parameters and shared values for fn.
        in_axes: Split selects a token, Group selects its group and None
            passes the same value to every call.
        out_axes: Split requests a result per token, Group a result per
            group and None a shared result.
        axis_name: Name used by axis_index to count tokens within a group.
        placement: Linen's logical names for the group and batch axes,
            or None when the caller leaves placement to the model.

    Returns:
        The result tree of fn with mapped axes in the requested positions.
        Unused rows of Split results are zero.

    Raises:
        TypeError: An axis marker is invalid.
        ValueError: The input shapes or requested output axes disagree
            with the computation.
    """
    axes = expand_axes(in_axes, args)
    arrays, tree = jax.tree.flatten(args)
    capacity = None
    values, specs = [], []
    for array, axis in zip(arrays, axes, strict=True):
        x = jnp.asarray(array)
        if axis is not None:
            x = jnp.moveaxis(x, normalize_axis(axis.axis, x.ndim), 0)
            if isinstance(axis, Split):
                if capacity is not None and x.shape[0] != capacity:
                    raise ValueError("Split inputs must have the same buffer length")
                capacity = x.shape[0]
                axis = Split(0)
            else:
                if x.shape[0] != sizes.size:
                    raise ValueError("Group axis must have one item per group")
                axis = Group(0)
        values.append(Value(x, axis))
        shape = x.shape[1:] if axis else x.shape
        # A Python scalar should follow the token's precision, just
        # as it would if the user called the function on one row.
        specs.append(
            jax.ShapeDtypeStruct(  # type: ignore[no-untyped-call]
                shape, x.dtype, weak_type=jax.typeof(x).weak_type
            )
        )

    program, outputs = jax.make_jaxpr(fn, return_shape=True)(
        *jax.tree.unflatten(tree, specs)
    )
    targets = expand_axes(out_axes, outputs)
    if (
        capacity is not None
        and any(isinstance(t, Split) for t in targets)
        and isinstance(sizes, jax.core.Tracer)
        and jax.sharding.get_abstract_mesh().size > 1
    ):
        # An array read through a closure is shared. Pass it as an
        # argument so a different owner can read it and differentiate
        # through it without retaining a tracer in the marker.
        if program.consts:
            graph = program.jaxpr
            values.extend(Value(x, None) for x in program.consts)
            graph = graph.replace(
                constvars=(), invars=(*graph.invars, *graph.constvars)
            )
            program = core.ClosedJaxpr(graph, ())
        sizes = mark_groups.bind(
            sizes,
            *(v.array for v in values),
            body=program,
            axis_name=axis_name,
            inputs=tuple(v.axis for v in values),
            outputs=tuple(targets),
            batches=(),
            placement=placement,
        )
    engine = Interpreter(sizes, capacity or 0, axis_name, VISITORS)
    results = engine.run(program, tuple(values), targets)
    leaves = []
    for value, target in zip(results, targets, strict=True):
        x, source = value
        if isinstance(target, Split):
            if capacity is None:
                raise ValueError("A Split output needs a Split input")
            x = engine.output(value)
        elif isinstance(target, Group):
            if isinstance(source, Split):
                raise ValueError(
                    "Got one result per token. Use Split(i) for this output."
                )
            if source is None:
                x = value.align(Group(0), engine).array
        elif source is not None:
            raise ValueError("out_axes=None requires a shared result")
        if target is not None:
            x = jnp.moveaxis(x, 0, normalize_axis(target.axis, x.ndim))
        leaves.append(x)
    return jax.tree.unflatten(jax.tree.structure(outputs), leaves)


#### transformation ####


def ragged_vmap(
    fn: Callable[..., Any],
    group_sizes: jax.Array,
    in_axes: Any = Split(0),
    out_axes: Any = Split(0),
    *,
    axis_name: Hashable | None = None,
) -> Callable[..., Any]:
    """Apply a function to each token with its group's parameters.

    Args:
        fn: Function that sees one token. Both mapped axes disappear
            inside the call, just like the mapped axis in jax.vmap.
        group_sizes: Nonnegative integer counts shaped [..., groups].
            The last axis lists groups. Leading axes index examples.
            Counts for each example must fit its buffer. Empty groups are allowed.
        in_axes: A marker or tree matching the positional arguments.
            Split(i) selects a token, Group(i) selects its group's item,
            and None shares an argument across all calls. Count Split axes
            after the batch axes. For counts [B, E], use Split(0) for
            tokens [B, T, D] and Group(0) for shared weights [E, D, H].
        out_axes: Split(i) stacks one result per token and zeros unused
            trailing rows. Group(i) stacks one result per group. None
            returns a shared value once. Split and Group outputs keep
            the leading batch axes. A Group(0) result has shape [B, E, ...].
        axis_name: Name passed to axis_index for token positions within each group.

    Returns:
        A function that accepts the packed inputs and returns all groups.

    Raises:
        TypeError: An axis marker or the group size dtype is invalid.
        ValueError: The shapes, axis specifications or group sizes disagree.
            The caller must check counts that are traced or split across hosts.
    """
    sizes = jnp.asarray(group_sizes)

    def example(counts: jax.Array, args: Any) -> Any:
        return map_tokens(fn, counts, args, in_axes, out_axes, axis_name, None)

    def mapped(*args: Any) -> Any:
        return map_examples(example, sizes, args, in_axes, out_axes)

    return mapped
