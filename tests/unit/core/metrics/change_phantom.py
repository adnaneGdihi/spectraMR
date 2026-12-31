"""Three noisy repetitions of a smooth four-coil object, for the change-probe tests."""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.fft_ops import fft2c

SIZE, COILS, SIGMA = 96, 4, 0.05


def maps() -> torch.Tensor:
    """``[1, C, H, W]`` unit coil maps."""
    grid = torch.linspace(-1, 1, SIZE)
    y, x = torch.meshgrid(grid, grid, indexing="ij")
    centres = [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)]
    s = torch.stack(
        [
            torch.exp(-((y - a) ** 2 + (x - b) ** 2) / 3) * torch.exp(1j * (a * x + b * y))
            for a, b in centres
        ]
    )
    return (s / s.abs().square().sum(0).sqrt())[None].to(torch.complex64)


def repetitions(slices: int = 6, seed: int = 0, sigma: float = SIGMA) -> list[torch.Tensor]:
    """Three ``[slices, C, H, W]`` k-space repetitions with white complex noise of std ``sigma``."""
    gen = torch.Generator().manual_seed(seed)
    grid = torch.linspace(-1, 1, SIZE)
    y, x = torch.meshgrid(grid, grid, indexing="ij")
    inside = torch.sigmoid(20 * (0.75 - (y**2 + x**2).sqrt()))
    objects = torch.stack([inside * (1 + 0.3 * torch.cos(4 * x + k)) for k in range(slices)])
    clean = fft2c(maps() * objects[:, None])
    return [
        clean + sigma * torch.randn(clean.shape, dtype=torch.complex64, generator=gen)
        for _ in range(3)
    ]
