# Adapted by Theseus for JAX. See VENDOR.md and accompanying licenses.
# Copyright (c) 2025, Tri Dao.

import cutlass
import cutlass.cute as cute

def assume_strides_aligned(t, *, canonicalize_singletons=False, align_bits=128):
    """Assume all strides except the last are divisible by `align_bits` (default 128 bits).

    Python int strides (e.g., stride=0 from GQA expand) are kept as-is
    since they're static and don't need alignment assumptions.
    Optionally zero unused dynamic singleton strides before assuming alignment.
    """
    divby = align_bits // t.element_type.width
    strides = tuple(
        s
        if isinstance(s, int)
        else cute.assume(
            s * cutlass.Int64(t.shape[i] != 1) if canonicalize_singletons else s,
            divby=divby,
        )
        for i, s in enumerate(t.stride[:-1])
    )
    return (*strides, t.stride[-1])


def assume_tensor_aligned(t, *, canonicalize_singletons=False, align_bits=128):
    """Rebuild a tensor with `align_bits`-aligned (default 128) stride assumptions. Passes
    through None."""
    if t is None:
        return None
    strides = assume_strides_aligned(
        t, canonicalize_singletons=canonicalize_singletons, align_bits=align_bits
    )
    return cute.make_tensor(t.iterator, cute.make_layout(t.shape, stride=strides))
