"""The tiny seed-0 cohort the equivariance characterisation golden and the operation test both run."""

import torch

RAMP = torch.linspace(-1.0, 1.0, 8).view(1, 1, 1, 8)
KNOBS = {
    "alpha": 0.2,
    "num_rotations_K": 4,
    "group": "SO2",
    "seed": 0,
    "max_shift_px": 2,
}


def ramp_op(y, csm=None):
    return y * RAMP


def equivariance_loader(seed: int) -> list[torch.Tensor]:
    """4 batches of ``[2, 1, 8, 8]`` noise drawn from ``seed``."""
    gen = torch.Generator().manual_seed(seed)
    return [torch.randn(2, 1, 8, 8, generator=gen) for _ in range(4)]
