"""Small deterministic inputs shared by the torchio contract tests."""

import torch


def ramp(shape=(5, 6, 7)) -> torch.Tensor:
    """(1, X, Y, Z) float32 volume whose value is its own flat index: every voxel is traceable."""
    n = shape[0] * shape[1] * shape[2]
    return torch.arange(n, dtype=torch.float32).reshape(1, *shape)


def subject(tio, tensor=None, **extra):
    return tio.Subject(a=tio.ScalarImage(tensor=ramp() if tensor is None else tensor), **extra)


def noise_subject(tio, seed: int, n: int = 8):
    g = torch.Generator().manual_seed(seed)
    return tio.Subject(
        t1=tio.ScalarImage(tensor=torch.rand(1, n, n, n, generator=g)),
        seg=tio.LabelMap(tensor=(torch.rand(1, n, n, n, generator=g) > 0.9).float()),
        name=f"s{seed}",
    )
