"""The one translator from a registry 2-D kernel call to spectramr_io's ``physics_registry`` table.

A kernel tagged :func:`native_axis` keeps its torch-era name, signature and defaults and hands the
call to :func:`call_native`, which owns everything the call needs before and after the seam:
the dtype refusal, the theta clamp, the split of keywords into options and tensor inputs, the
voxel size, the real-to-complex lift and the output domain. The device is ``x.device``, read in
``degrade_seam`` and nowhere else.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, TypeVar

import torch

from spectramr.infrastructure.physics.degrade_seam import UnsupportedDegradationError, degrade_axis

__all__ = [
    "NativeDecl",
    "NativeDomain",
    "call_native",
    "declared_native_axes",
    "native_axis",
    "native_axis_of",
    "split_kwargs",
]

_F = TypeVar("_F", bound=Callable[..., Any])


class NativeDomain(StrEnum):
    """What the retired torch kernel returned, which the native complex result is cast back to."""

    COMPLEX = "complex"  # the complex result as it is, whether ``x`` was real or complex
    KEEP_REAL = (
        "keep_real"  # a real ``x`` gets the real part (signed); a complex ``x`` stays complex
    )
    MAGNITUDE = "magnitude"  # ``|out|``, whatever ``x`` was


@dataclass(frozen=True, slots=True)
class NativeDecl:
    """How one registry axis is called on spectramr_io."""

    axis: str
    domain: NativeDomain
    reads_voxel: bool


_DECLARED: dict[str, NativeDecl] = {}
_TAG = "__native_axis__"


def native_axis(
    axis: str, *, domain: NativeDomain, reads_voxel: bool = False
) -> Callable[[_F], _F]:
    """Tag a 2-D registry kernel as the spectramr_io call for ``axis``; the function is unchanged."""
    if not isinstance(domain, NativeDomain):
        raise ValueError(f"native_axis {axis!r}: domain must be a NativeDomain, got {domain!r}")

    def tag(fn: _F) -> _F:
        if axis in _DECLARED:
            raise ValueError(f"native axis {axis!r} is declared twice")
        _DECLARED[axis] = NativeDecl(axis, domain, reads_voxel)
        setattr(fn, _TAG, axis)
        return fn

    return tag


def native_axis_of(fn: Callable[..., Any]) -> str | None:
    """The axis ``fn`` was tagged for by :func:`native_axis`, or ``None`` for an untagged kernel."""
    return getattr(fn, _TAG, None)


def declared_native_axes() -> frozenset[str]:
    """The axes tagged so far in this process."""
    return frozenset(_DECLARED)


def split_kwargs(axis: str, kwargs: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(options, inputs)``: a tensor is an input, a mapping of tensors is ``key.k`` inputs."""
    options: dict[str, Any] = {}
    inputs: dict[str, Any] = {}
    for key, value in kwargs.items():
        if isinstance(value, bool):
            raise ValueError(f"{axis}: {key} must be a positive number, not a bool, got {value!r}")
        if isinstance(value, torch.Tensor):
            inputs[key] = value
        elif isinstance(value, Mapping):
            bad = sorted(str(k) for k, v in value.items() if not isinstance(v, torch.Tensor))
            if bad:
                raise ValueError(f"{axis}: {key} must map names to tensors; not tensors: {bad}")
            inputs.update({f"{key}.{k}": v for k, v in value.items()})
        else:
            options[key] = value
    return options, inputs


def call_native(
    axis: str,
    x: torch.Tensor,
    theta: float,
    seed: int,
    /,  # positional-only, so a kernel option may be called ``axis``
    *,
    voxel_mm: Any = None,
    **kwargs: Any,
) -> torch.Tensor:
    """``axis`` at ``theta`` on the ``(B, C, H, W)`` slice batch ``x``, run by spectramr_io."""
    decl = _DECLARED.get(axis)
    if decl is None:
        raise LookupError(f"{axis!r} is not a declared native axis; declared: {sorted(_DECLARED)}")
    if x.dtype not in (torch.float32, torch.complex64):
        raise UnsupportedDegradationError(
            f"{axis}: x must be float32 or complex64, got {x.dtype}; spectramr_io runs no other"
        )
    theta = min(1.0, max(0.0, float(theta)))
    options, inputs = split_kwargs(axis, kwargs)
    if decl.reads_voxel:
        inputs["voxel_mm"] = voxel_mm
    elif voxel_mm is not None:
        raise ValueError(f"{axis}: reads no voxel size, got voxel_mm={voxel_mm!r}")
    xc = x if x.is_complex() else x.to(torch.complex64)
    out = degrade_axis(
        "physics_registry", axis, xc, theta, int(seed),
        options=options or None, inputs=inputs or None,
    )  # fmt: skip
    if decl.domain is NativeDomain.MAGNITUDE:
        return out.abs()
    if decl.domain is NativeDomain.KEEP_REAL and not x.is_complex():
        return out.real.contiguous()
    return out
