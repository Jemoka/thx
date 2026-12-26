# FlashAttention device sources

Theseus adapts [flash-attn-4 4.0.0b45](https://pypi.org/project/flash-attn-4/4.0.0b45/)
under BSD-3-Clause and five modules from
[quack-kernels 0.6.5](https://pypi.org/project/quack-kernels/0.6.5/) under Apache-2.0.
Keep both licenses, the FlashAttention authors and the notices in the files.
The wheels are source archives for maintainers. Workers install the NVIDIA
CUTLASS DSL wheel pinned in the CUDA dependency groups. They import these
modules lazily via the JAX adapter in the parent directory.

| Source | Purpose |
|---|---|
| `flash_fwd.py`, `flash_bwd.py`, `ampere_helpers.py` | SM80 family including Ada, asynchronous copies and warp MMA |
| `flash_{fwd,bwd}_sm90.py` | Hopper TMA and WGMMA |
| `flash_{fwd,bwd}_sm100.py`, `blackwell_helpers.py`, `mma_sm100_desc.py` | Datacenter Blackwell tensor memory and TCGen05 |
| `flash_{fwd,bwd}_sm120.py` | RTX Blackwell shared memory limits with warp MMA |
| `flash_bwd_{preprocess,postprocess}.py`, `bwd_accum_tile.py` | Row statistics, FP32 accumulation layout, scaling and conversion |
| `config.py`, `tile_scheduler.py` | Select a launch configuration and assign work |
| `block_sparsity.py`, `block_sparse_utils.py`, `mask.py` | Sparse tensor layout, traversal and visibility |
| `quack/` and remaining helpers | Layouts, transfers, pipeline, softmax and shared device code |

[Dao's C++ FA3](https://github.com/Dao-AILab/flash-attention/tree/928cdea0aaa96ea99a366109cc64d4207a69b84d/hopper)
uses CUTLASS and its C++ CuTe library. The
[Python CuTe DSL implementations](https://github.com/Dao-AILab/flash-attention/tree/928cdea0aaa96ea99a366109cc64d4207a69b84d/flash_attn/cute)
generate GPU kernels independently. The SM90 files use Hopper instructions
without loading FA3's compiled extension. The two wheel hashes in
`tools/vendor_fa4.py` identify the exact source snapshot.

The snapshot omits upstream package initializers, Torch dispatch, autograd
and benchmarks. Theseus supplies fixed lengths, one split, unpacked GQA,
single-CTA MMA and a saved natural-log row normalizer. The planner's Torch
dtype names are strings. The JAX adapters own the stream, shapes, output
buffers and backward scratch. Other upstream options are outside this adapter.

The SM80 backward implementation accepts sparse metadata upstream but
walks a contiguous range. `tools/vendor_fa4_sm80.patch` carries a small
change shared with SM120. Each key tile visits the partial query tiles
first and the full ones second. The partial tiles use Dao's existing
mask callback. The same lookup maps each loop position to a query tile
when prefetching, masking and adding to dQ. Pipeline counters continue
to count visits even when there are gaps between query tiles.
The four-warp SM120 configuration fits SM8x's shared memory budget too.

The fixed-length SM80 and SM90 launchers default to Dao's single-tile
scheduler. In causal backward the adapter launches all heads of the
first key tile first. For padded causal forward it starts with the
last query tile. These tiles have the most potential work.
The lists still control which tiles each block visits and in what order.
SM120 inherits both SM80 launchers.

## Refresh

From the checkout root with Python 3.11 or later, download the pure Python
wheels without dependencies. Use a new directory for the downloads.

```sh
python -m pip download --only-binary=:all: --no-deps --dest /tmp/fa4-sources \
  flash-attn-4==4.0.0b45 quack-kernels==0.6.5
python tools/vendor_fa4.py /tmp/fa4-sources/flash_attn_4-*.whl /tmp/fa4-sources/quack_kernels-*.whl
```

The script checks both SHA-256 digests before extracting code. It selects
release-specific source ranges, makes imports relative, inlines the register
conversion and nests compile-time guards to avoid QuACK's process-wide
tensor and AST patches. It expands one ellipsis index, marks modified
files, trims trailing spaces and applies the SM80 patch with Git.
Change the generator for any further edits. When updating releases,
review the selected ranges, changed imports, guard sites and upstream
licenses. Remove obsolete modules. Check regeneration, the built wheel and
`tests/test_attention_flash.py` on each target GPU. Verify the lowered JAX
program contains the CUTLASS call and that a fresh process leaves Torch
unloaded. The repository's lint hooks exclude generated source here.
