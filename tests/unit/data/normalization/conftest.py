"""Shared inputs for the normalization tests."""

from __future__ import annotations

import torch


def seeded_input(dtype: torch.dtype, shape, seed: int = 0, gain: float = 1.0) -> torch.Tensor:
    """A seeded Gaussian tensor of ``dtype`` (complex: independent real and imaginary parts)."""
    g = torch.Generator().manual_seed(seed)
    if dtype.is_complex:
        parts = torch.randn(*shape, generator=g), torch.randn(*shape, generator=g)
        return torch.complex(*parts).to(dtype) * gain
    return torch.randn(*shape, generator=g).to(dtype) * gain


def eps_of(dtype: torch.dtype) -> float:
    """Machine epsilon of ``dtype``'s real precision."""
    return torch.finfo(dtype).eps
