"""Chip families used to select MoE kernels."""

TPU = ("tpu-v4", "tpu-v5e", "tpu-v5p", "tpu-v6e")
HOPPER = ("h100", "h200", "gh200")
BLACKWELL = ("b100", "b200", "b300", "b6000", "gb10", "rtx5090")
AMPERE_AND_ADA = (
    "a100",
    "a100-pcie-40gb",
    "a100-sxm4-80gb",
    "a5000",
    "a6000",
    "rtx3090",
    "ada6000",
    "l40",
    "l40s",
)
