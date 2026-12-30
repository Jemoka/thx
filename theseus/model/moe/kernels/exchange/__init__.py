"""Run packed expert rows on the devices that own their parameters.

Use these kernels when you already have a routing permutation and want
to control the local projection. A model author can use MoE instead.
IndexedExchange sends one copy of a token per GPU. ContiguousExchange
sends one copy per choice on TPU. Both return the same weighted sum,
up to rounding.

Consider two devices with two experts each. Experts 0 and 2 read the
first feature. Experts 1 and 3 read the second. Each device has one
token and chooses both experts on the other device.

The projection receives rows, a count for each local expert, and the
original positions within each group. A GPU can reuse a row for two
choices, so it also provides indices for reading tokens and writing
answers. TPU rows arrive in expert order.

    import jax
    import jax.numpy as jnp
    from theseus.model.moe.kernels.exchange import IndexedExchange
    from theseus.model.moe.ragged_vmap import Group

    def project(rows, sizes, permutation, positions, matrices):
        if permutation is None:
            return jax.lax.ragged_dot(rows, matrices, sizes)
        read, write = permutation
        answers = jax.lax.ragged_dot(rows[read], matrices, sizes)
        return jnp.zeros_like(answers).at[write].set(answers)

    dtype = jnp.bfloat16
    x = jnp.array([[[4, 8]], [[12, 16]]], dtype)
    matrices = jnp.array([[[1], [0]], [[0], [1]]] * 2, dtype)
    counts = jnp.array([[0, 0, 1, 1], [1, 1, 0, 0]])
    order = jnp.array([[0, 1], [0, 1]])
    valid = jnp.ones_like(order, dtype=bool)
    scores = jnp.array([[0.25, 0.75], [0.5, 0.5]], dtype)

    # "ep" names the mesh axis that splits both senders and experts.
    exchange = IndexedExchange(
        project=project,
        answer=jax.ShapeDtypeStruct((1,), dtype),
        batch=("ep",),
        owners=("ep",),
        parameters=((Group(0), None),),
    )
    mesh = jax.make_mesh((2,), ("ep",), axis_types=(jax.sharding.AxisType.Auto,))
    with jax.set_mesh(mesh):
        y = exchange(x, counts, order, valid, scores, matrices)

The first token gets 0.25 × 4 + 0.75 × 8 = 7. The second gets
0.5 × 12 + 0.5 × 16 = 14. The result has shape [2, 1, 1].
For a TPU mesh, use ContiguousExchange with the same arguments.
"""

from .gpu import IndexedExchange
from .tpu import ContiguousExchange

__all__ = ["IndexedExchange", "ContiguousExchange"]
