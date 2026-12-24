"""Adapters over the coil ops of ``spectramr_io``.

``unit_rss``, ``mix``, ``rss``, ``magnitude``, ``mask_covariance`` and ``keep_subset`` run the
``coils:*`` tensor ops, whose device picks the backend (host kernels on CPU, CUDA on torch's
current stream without a host sync). The other ops read and write numpy buffers, so they serve
CPU tensors only. No op is differentiable or takes half precision, so such inputs keep the torch
expression at the call site: ``on_device`` (``reduces`` for the reductions, ``on_host`` for the
CPU-only ops) is the test.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from spectramr.core import native_extension
from spectramr.core.device_backend.cuda import CudaBackend

coil_ops = native_extension.extension_submodule(
    "spectramr.infrastructure.physics.coil_native needs the spectramr_io coil ops",
    "coil_ops",
    ("unit_coil_rss", "coil_mix", "sense_combine"),
)
reduce_ops = native_extension.extension_submodule(
    "spectramr.infrastructure.physics.coil_native needs the spectramr_io coil reductions",
    "coil_reduce_ops",
    ("rss", "magnitude", "mask_covariance", "coil_subset_keep"),
)
native = native_extension.extension_for(
    "spectramr.infrastructure.physics.coil_native needs the spectramr_io coil ops",
    (
        "zero_coils_into",
        "fit_coil_bases_into",
        "apply_coil_bases_into",
        "coil_dropout_keep_into",
        "sense_combine_into",
    ),
)

_REAL = {torch.float32: torch.complex64, torch.float64: torch.complex128}
_COMPLEX = {torch.complex64: torch.complex64, torch.complex128: torch.complex128}
_PRECISION = {**_REAL, **_COMPLEX}


def on_device(*tensors: torch.Tensor) -> bool:
    """Whether ``unit_rss`` / ``mix`` take these tensors on their own device: a supported dtype
    (not the half precision of autocast) and no autograd graph, which the ops would cut."""
    return all(
        t.dtype in _PRECISION and not (torch.is_grad_enabled() and t.requires_grad)
        for t in tensors
    )


def reduces(*tensors: torch.Tensor) -> bool:
    """Whether ``rss`` / ``magnitude`` / ``mask_covariance`` take these: :func:`on_device`, minus
    the double precision their CUDA kernels reject."""
    double = (torch.float64, torch.complex128)
    return on_device(*tensors) and not any(
        t.device.type == CudaBackend.device_type and t.dtype in double for t in tensors
    )


def on_host(*tensors: torch.Tensor) -> bool:
    """Whether every tensor is a CPU tensor :func:`on_device` accepts."""
    return all(t.device.type == "cpu" for t in tensors) and on_device(*tensors)


def takes_adjoint(img: torch.Tensor, maps: torch.Tensor) -> bool:
    """Whether :func:`sense_adjoint` serves this pair: one-shape complex64 CUDA, no autograd."""
    return (
        img.shape == maps.shape
        and img.dtype == maps.dtype == torch.complex64
        and img.device.type == maps.device.type == CudaBackend.device_type
        and on_device(img, maps)
    )


def sense_adjoint(img: torch.Tensor, maps: torch.Tensor) -> torch.Tensor:
    """``sum_c conj(maps) img`` over axis 1, the coil axis kept as 1."""
    return coil_ops.sense_combine(img.detach(), maps.detach(), 1, None).unsqueeze(1)


def unit_rss(maps: torch.Tensor, coil_dim: int, eps: float) -> torch.Tensor:
    """``maps / sqrt(sum_c |maps_c|^2 + eps)`` along ``coil_dim``, on ``maps``' device."""
    return coil_ops.unit_coil_rss(maps.detach(), coil_dim % maps.dim(), eps)


def zero_coils(
    x: torch.Tensor, drop: torch.Tensor, per_coil: int = 1, rule: str = "multiply"
) -> torch.Tensor:
    """``x`` with the coils ``drop`` ``(C,)`` marks zeroed along axis 0; ``per_coil`` channels each."""
    src = x.contiguous()
    out = torch.empty_like(src)
    native.zero_coils_into(
        src.numpy(), out.numpy(), drop.contiguous().numpy(), per_coil, None, rule
    )
    return out


def keep_subset(
    coils: int, indices: Sequence[int], device: torch.device | str = "cpu"
) -> torch.Tensor:
    """The ``(coils,)`` bool keep set of the fixed ``indices`` on ``device``."""
    return reduce_ops.coil_subset_keep(coils, indices, device=device)


def keep_dropout(
    coils: int, probability: float, min_coils: int, fired: bool, count: int, perm: Sequence[int]
) -> torch.Tensor:
    """The ``(coils,)`` bool keep set of one ``CoilDropout`` draw (``fired``, ``count``, ``perm``)."""
    keep = torch.zeros(coils, dtype=torch.bool)
    native.coil_dropout_keep_into(
        keep.numpy(),
        probability,
        min_coils,
        draws=(bool(fired), int(count), [int(i) for i in perm]),
    )
    return keep


def fit_bases(
    x: torch.Tensor, num_virtual_coils: int, calibration_lines: int | None, solver: str
) -> torch.Tensor:
    """Per-slice bases ``(S, C, K)`` of ``x`` ``(S, C | 2C, H, W)`` (``svd`` or ``eigh``)."""
    src = x.contiguous()
    s, ch = src.shape[:2]
    coils = ch if src.is_complex() else ch // 2
    bases = torch.empty((s, coils, num_virtual_coils), dtype=_PRECISION[src.dtype])
    native.fit_coil_bases_into(
        src.numpy(), bases.numpy(), num_virtual_coils, calibration_lines, solver
    )
    return bases


def apply_bases(x: torch.Tensor, bases: torch.Tensor) -> torch.Tensor:
    """``bases[s]^H x[s]``: ``(S, C | 2C, H, W)`` into ``(S, K | 2K, H, W)`` of ``x``'s layout."""
    src = x.contiguous()
    kk = bases.shape[2]
    out = torch.empty(
        (src.shape[0], kk if src.is_complex() else 2 * kk, *src.shape[2:]), dtype=src.dtype
    )
    b = bases.to(_PRECISION[src.dtype]).contiguous()
    native.apply_coil_bases_into(src.numpy(), b.numpy(), out.numpy())
    return out


def mix(m: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """``out[..., k, h, w] = sum_c m[(b,) k, c] x[..., c, h, w]`` over the coil axis ``-3``."""
    lead, ch, tail = x.shape[:-3], x.shape[-3], x.shape[-2:]
    flat = x.detach().reshape(-1, ch, tail.numel())
    out = coil_ops.coil_mix(m.detach().to(_PRECISION[x.dtype]), flat)
    return out.reshape(*lead, out.shape[1], *tail)


def magnitude(x: torch.Tensor) -> torch.Tensor:
    """``x.abs()`` of a complex tensor on its device; torch's hypot bitwise on CPU."""
    return reduce_ops.magnitude(x.detach())


def rss(x: torch.Tensor, axis: int, keepdim: bool = True) -> torch.Tensor:
    """``sqrt(sum(|x|^2, axis))`` on ``x``'s device; on CPU bitwise in float32, 1 ulp in float64."""
    return reduce_ops.rss(x.detach(), axis, keepdim)


def sense_combine(
    img: torch.Tensor, maps: torch.Tensor, coil_axis: int, min_support_frac: float
) -> torch.Tensor:
    """``coil_combine_sense`` of same-shape complex CPU ``img`` and ``maps``, the coil axis kept as 1."""
    a, m = img.contiguous(), maps.contiguous()
    axis = coil_axis % a.dim()
    out = torch.empty([n for i, n in enumerate(a.shape) if i != axis], dtype=a.dtype)
    native.sense_combine_into(a.numpy(), m.numpy(), out.numpy(), axis, float(min_support_frac))
    return out.unsqueeze(axis)


def mask_covariance(cov: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """``cov`` with the rows and columns of the coils ``keep`` ``(C,)`` drops zeroed."""
    return reduce_ops.mask_covariance(cov.detach(), keep.to(cov.device, non_blocking=True))
