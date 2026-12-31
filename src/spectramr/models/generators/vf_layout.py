"""The ``[re..., im...]`` block layout the virtual-fiducial generators read.

``fft2c`` pairs neighbouring channels of a real tensor instead, which mixes coils beyond one.
"""

from __future__ import annotations

import torch


def block_to_complex(x: torch.Tensor) -> torch.Tensor:
    """Every coil of a ``[B, 2C, H, W]`` block stack as complex; complex input passes through."""
    if torch.is_complex(x):
        return x
    half = x.shape[1] // 2
    return torch.complex(x[:, :half], x[:, half:])


def first_coil(x: torch.Tensor) -> torch.Tensor:
    """The first coil as complex ``[B, 1, H, W]``; a single real channel has no imaginary part."""
    if torch.is_complex(x):
        return x[:, :1]
    if x.shape[1] == 1:
        return torch.complex(x, torch.zeros_like(x))
    half = x.shape[1] // 2
    return torch.complex(x[:, :1], x[:, half : half + 1])
