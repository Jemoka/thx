"""Refresh the Torch-free CuTe attention sources from verified upstream wheels.

Run from the repo root with paths to the Dao and QuACK wheels, in that order.
This is a maintainer operation. Neither wheel is installed or executed.
"""

import ast
import hashlib
from pathlib import Path
from textwrap import indent
import re
import subprocess
import sys
from zipfile import ZipFile


DEST = Path("theseus/model/attention/backend/fa4/vendor")
FLASH = "1fa0db9e5df9dbc7ad009653e3a8fa63ad80fa237c072ad9071dcada33f4c52f"
QUACK = "df1ddd31366c82eb9692fe087c671209189dcbde53c909c81a865d4ee66b158d"


#### public functions ####


def wheel(path: str, digest: str) -> ZipFile:
    """Open a wheel only if it matches the release used for the source selection.

    Args:
        path: Local path to the downloaded wheel.
        digest: Expected SHA-256 digest of the entire wheel in hexadecimal.

    Returns:
        The verified archive, opened for reading.

    Raises:
        ValueError: The archive differs from the pinned release.
    """
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected release artifact: {path}")
    return ZipFile(path)


def source(archive: ZipFile, path: str, *ranges: tuple[int, int]) -> str:
    """Read a Python module or selected parts of it without importing the package.

    Args:
        archive: Verified wheel containing the module.
        path: Path inside the archive without the .py extension.
        *ranges: Inclusive pairs of line numbers, starting at one. Omit
            them to read the entire file.

    Returns:
        The source text, with a blank line between selected ranges.
    """
    text = archive.read(path + ".py").decode()
    if not ranges:
        return text
    lines = text.splitlines()
    return "\n\n".join("\n".join(lines[a - 1 : b]) for a, b in ranges)


def write(name: str, text: str) -> None:
    """Adapt a device module for Theseus and write it into the vendor directory.

    The rewritten imports stay inside the snapshot. A few operations
    that normally depend on QuACK changing CuTe globally are expressed
    directly in the affected modules.

    Args:
        name: Destination path relative to the vendor directory, without
            the .py extension.
        text: Python source selected from a verified wheel.
    """
    text = text.replace("from flash_attn.cute.", "from .")
    text = text.replace("from flash_attn.cute import", "from . import")
    text = re.sub(r"^import flash_attn\.cute\.", "from . import ", text, flags=re.M)
    if name.startswith("quack/"):
        text = text.replace("from quack.", "from .").replace(
            "from quack import", "from . import"
        )
    else:
        text = text.replace("from quack", "from .quack")
    if name == "quack/copy_utils":
        # Avoid QuACK's global Tensor.__getitem__ patch for ellipses.
        text = text.replace(
            "tRS_sC[..., dst_idx]",
            "tRS_sC[(None,) * (cute.rank(tRS_sC) - 1) + (dst_idx,)]",
        )
        # Inline QuACK's register conversion instead of adding Tensor.to globally.
        text = text.replace(
            "src = src.to(dst.element_type, loc=loc, ip=ip)",
            "converted = cute.make_rmem_tensor_like(src, dst.element_type, loc=loc, ip=ip)\n"
            "        converted.store(src.load(loc=loc, ip=ip).to(dst.element_type, loc=loc, ip=ip), loc=loc, ip=ip)\n"
            "        src = converted",
        )
    # Let the JAX adapter supply a schedule for padded causal rows.
    # Leave Dao's dense causal and variable-length choices intact.
    scheduler_bases = {
        "flash_fwd": "FlashAttentionForwardBase",
        "flash_bwd": "FlashAttentionBackwardSm80",
        "flash_bwd_sm90": "FlashAttentionBackwardSm90",
    }
    if name in scheduler_bases:
        declaration = f"class {scheduler_bases[name]}:"
        text = text.replace(
            declaration,
            declaration + "\n    tile_scheduler = SingleTileScheduler\n",
        ).replace(
            "TileScheduler = SingleTileScheduler", "TileScheduler = self.tile_scheduler"
        )
    if name == "flash_fwd_sm90":
        text = text.replace(
            "SingleTileScheduler\n                if const_expr(not self.is_causal",
            "self.tile_scheduler\n                if const_expr(not self.is_causal",
        )
    # QuACK normally patches the process-wide CuTe AST visitor. Nest these
    # guards in source so absent TMA descriptors and sparse lists stay dead.
    if name in (
        "flash_fwd_sm90",
        "flash_fwd_sm100",
        "flash_bwd_sm90",
        "flash_bwd_sm100",
    ):
        lines = text.splitlines(keepends=True)
        guards = [
            node
            for node in ast.walk(ast.parse(text))
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.BoolOp)
            and isinstance(node.test.op, ast.And)
        ]
        for node in sorted(guards, key=lambda n: n.lineno, reverse=True):
            start = node.lineno - 1
            prefix, sep, dynamic = lines[start].partition(") and ")
            if not sep or prefix.strip() not in (
                "if const_expr(self.ragged_tma_V",
                "if const_expr(self.ragged_kv_tma",
                "if const_expr(self.ragged_q_tma",
                "if const_expr(not self.use_block_sparsity",
            ):
                continue
            end = node.body[-1].end_lineno
            lines[start:end] = [
                prefix + "):\n",
                " " * (node.col_offset + 4) + "if " + dynamic,
                indent("".join(lines[start + 1 : end]), "    "),
            ]
        text = "".join(lines)
    text = "\n".join(line.rstrip() for line in text.splitlines())
    header = "# Adapted by Theseus for JAX. See VENDOR.md and accompanying licenses.\n"
    (DEST / (name + ".py")).write_text(header + text.rstrip() + "\n")


#### refresh the source snapshot ####


if __name__ == "__main__":
    (DEST / "quack").mkdir(parents=True, exist_ok=True)
    (DEST / ".thx_disclose").touch()
    with wheel(sys.argv[1], FLASH) as fa, wheel(sys.argv[2], QUACK) as quack:
        for archive, name, target in [
            (fa, "LICENSE", "LICENSE.flash-attention"),
            (fa, "AUTHORS", "AUTHORS.flash-attention"),
            (quack, "LICENSE", "LICENSE.quack"),
        ]:
            (path,) = [n for n in archive.namelist() if n.endswith("/licenses/" + name)]
            (DEST / target).write_bytes(archive.read(path))

        for module in (
            "ampere_helpers barrier blackwell_helpers block_info block_sparse_utils "
            "bwd_accum_tile flash_bwd flash_bwd_sm90 flash_bwd_sm100 flash_bwd_sm120 "
            "flash_bwd_preprocess flash_bwd_postprocess "
            "compat copy_utils fa_logging fast_math flash_fwd flash_fwd_sm90 "
            "flash_fwd_sm100 flash_fwd_sm120 mask mma_sm100_desc named_barrier "
            "pack_gqa paged_kv pipeline seqlen_info softmax tensormap_utils tile_scheduler"
        ).split():
            write(module, source(fa, "flash_attn/cute/" + module))

        # Omit Torch host functions and MLA configuration.
        write("config", source(fa, "flash_attn/cute/config", (1, 2723), (3168, 4249)))
        write("utils", source(fa, "flash_attn/cute/utils", (1, 63), (271, 1125)))
        write(
            "block_sparsity",
            source(fa, "flash_attn/cute/block_sparsity", (1, 7), (17, 37)),
        )
        write(
            "cute_dsl_utils",
            source(fa, "flash_attn/cute/cute_dsl_utils", (1, 1), (15, 16), (115, 144)),
        )
        for module in ("copy_utils", "layout_utils", "sm90_utils"):
            write("quack/" + module, source(quack, "quack/" + module))
        write("quack/utils", source(quack, "quack/utils", (1, 11), (127, 134)))
        write(
            "quack/cute_dsl_utils",
            source(
                quack,
                "quack/cute_dsl_utils",
                (1, 5),
                (17, 18),
                (21, 24),
                (160, 175),
                (270, 281),
            ),
        )

    # The upstream SM80 backward accepts block metadata but does not use it.
    # Keep the two tile lists as a small, reviewable diff against Dao.
    patch = Path(__file__).with_name("vendor_fa4_sm80.patch")
    subprocess.run(["git", "apply", str(patch)], check=True)
