"""Typing and encoding for the volumes layer: aliases, protocols, domain tags, complex layouts."""

from __future__ import annotations

from typing import Any, NewType, Protocol, runtime_checkable

import torch
from torch import Tensor

from spectramr.config.schemas.enums import ComplexLayout, VolumeDomain
from spectramr.core.types import CoilSens, Image, KSpace, Mask
from spectramr.domain.entities.data.types import MRIBatchDict

__all__ = [
    "CoilSens",
    "ComplexLayout",
    "Image",
    "ImageTensor",
    "KSpace",
    "KSpaceTensor",
    "MRIBatchDict",
    "Mask",
    "PatchLocation",
    "Sample",
    "VolumeDomain",
    "as_image",
    "as_kspace",
    "channel_stacked_to_complex",
    "complex_to_channel_stacked",
    "complex_to_interleaved",
    "complex_to_split",
    "convert_layout",
    "domain_of",
    "interleaved_to_complex",
    "split_to_complex",
]

KSpaceTensor = NewType("KSpaceTensor", Tensor)
ImageTensor = NewType("ImageTensor", Tensor)


@runtime_checkable
class Sample(Protocol):
    """One loader output: a mapping from field name to tensor or metadata."""

    def __getitem__(self, key: str) -> Any: ...
    def keys(self) -> Any: ...


@runtime_checkable
class PatchLocation(Protocol):
    """``(i_ini, j_ini, k_ini, i_fin, j_fin, k_fin)`` of a patch inside its volume."""

    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> int: ...


_COMPLEX_OF = {torch.float32: torch.complex64, torch.float64: torch.complex128}


def _require_complex(x: Tensor) -> None:
    if not x.is_complex():
        raise ValueError(f"expected a complex tensor, got {x.dtype}")


def _require_real_float(x: Tensor) -> None:
    if x.dtype not in _COMPLEX_OF:
        raise ValueError(f"expected float32 or float64, got {x.dtype}")


def as_kspace(x: Tensor) -> KSpaceTensor:
    _require_complex(x)
    return KSpaceTensor(x)


def as_image(x: Tensor) -> ImageTensor:
    return ImageTensor(x)


def domain_of(x: Tensor) -> VolumeDomain:
    return VolumeDomain.KSPACE if x.is_complex() else VolumeDomain.IMAGE


def complex_to_interleaved(x: Tensor) -> Tensor:
    _require_complex(x)
    return torch.view_as_real(x)


def interleaved_to_complex(x: Tensor) -> Tensor:
    _require_real_float(x)
    if x.ndim < 1 or x.shape[-1] != 2:
        raise ValueError(f"interleaved layout needs a trailing dim of 2, got {tuple(x.shape)}")
    return torch.view_as_complex(x.contiguous())


def complex_to_channel_stacked(x: Tensor, dim: int = -3) -> Tensor:
    """``(..., C, H, W, ...)`` complex to ``(..., 2C, H, W, ...)`` real, re and im adjacent per channel.

    ``dim`` is the channel axis and needs at least two axes after it. The result is a new contiguous
    tensor written in one copy.
    """
    _require_complex(x)
    if x.ndim < 3:
        raise ValueError(f"channel-stacked layout needs (..., C, H, W), got {tuple(x.shape)}")
    c = dim + x.ndim if dim < 0 else dim
    if not 0 <= c <= x.ndim - 3:
        raise ValueError(f"channel axis {dim} needs two axes after it in {tuple(x.shape)}")
    # clone, not reshape: reshape returns a view of the input when C == 1.
    ri = torch.view_as_real(x).movedim(-1, c + 1).clone(memory_format=torch.contiguous_format)
    return ri.flatten(c, c + 1)


def channel_stacked_to_complex(x: Tensor) -> Tensor:
    _require_real_float(x)
    if x.ndim < 3 or x.shape[-3] % 2:
        raise ValueError(f"channel-stacked layout needs an even channel dim, got {tuple(x.shape)}")
    ri = x.unflatten(-3, (x.shape[-3] // 2, 2))
    return torch.complex(ri.select(-3, 0), ri.select(-3, 1))


def complex_to_split(x: Tensor) -> tuple[Tensor, Tensor]:
    _require_complex(x)
    return x.real, x.imag


def split_to_complex(real: Tensor, imag: Tensor) -> Tensor:
    _require_real_float(real)
    if real.shape != imag.shape or real.dtype != imag.dtype:
        raise ValueError("real and imag parts must share shape and dtype")
    return torch.complex(real, imag)


_TO_NATIVE = {
    ComplexLayout.NATIVE: lambda x: x,
    ComplexLayout.INTERLEAVED: interleaved_to_complex,
    ComplexLayout.CHANNEL_STACKED: channel_stacked_to_complex,
    ComplexLayout.SPLIT: lambda x: split_to_complex(*x),
}
_FROM_NATIVE = {
    ComplexLayout.NATIVE: lambda x: x,
    ComplexLayout.INTERLEAVED: complex_to_interleaved,
    ComplexLayout.CHANNEL_STACKED: complex_to_channel_stacked,
    ComplexLayout.SPLIT: complex_to_split,
}


def convert_layout(x: Any, src: ComplexLayout | str, dst: ComplexLayout | str) -> Any:
    """Convert between complex layouts through the native one; an unknown layout raises."""
    src, dst = ComplexLayout(src), ComplexLayout(dst)
    native = _TO_NATIVE[src](x)
    if src is ComplexLayout.NATIVE:
        _require_complex(native)
    return _FROM_NATIVE[dst](native)
