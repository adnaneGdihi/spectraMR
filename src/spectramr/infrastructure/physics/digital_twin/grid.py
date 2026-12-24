"""Normalised ``[-1, 1]`` coordinate grids, built once per ``(size, device, dtype)``."""

from __future__ import annotations

import functools

import torch

from spectramr.core.device_backend import backend_for

__all__ = ["normalised_axis", "normalised_grid"]


def _resolve(
    device: torch.device | str, dtype: torch.dtype | None
) -> tuple[torch.device, torch.dtype]:
    dev = torch.device(device)
    backend = backend_for(dev)
    if backend.is_accelerator and dev.index is None:
        dev = backend.device()
    return dev, torch.get_default_dtype() if dtype is None else dtype


@functools.lru_cache(maxsize=64)
def _axis(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    # Built outside inference mode so a cached grid stays usable inside an autograd graph.
    with torch.inference_mode(False):
        return torch.linspace(-1, 1, n, device=device, dtype=dtype)


@functools.lru_cache(maxsize=64)
def _grid(
    h: int, w: int, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.inference_mode(False):
        return torch.meshgrid(_axis(h, device, dtype), _axis(w, device, dtype), indexing="ij")


def normalised_axis(
    n: int, device: torch.device | str, dtype: torch.dtype | None = None
) -> torch.Tensor:
    """``linspace(-1, 1, n)``; the tensor is shared, so callers must not write to it."""
    return _axis(n, *_resolve(device, dtype))


def normalised_grid(
    h: int, w: int, device: torch.device | str, dtype: torch.dtype | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(Y, X)`` of ``meshgrid(linspace(-1, 1, h), linspace(-1, 1, w), indexing="ij")``; shared, read-only."""
    return _grid(h, w, *_resolve(device, dtype))
