"""Kernels for rows grouped by expert.

The fused GPU projections keep their Triton implementation. For BF16
projections between widths 2048 and 768, JAX 0.10.2 already emits WGMMA
on Hopper and TCGen05 on Blackwell in both the forward and backward passes.
Other shapes and compiler versions can select different instructions.
"""

from .permute_project import PermuteProject
from .project_combine import ProjectCombine
from .ragged_dot import RaggedDot

__all__ = ["PermuteProject", "ProjectCombine", "RaggedDot"]
