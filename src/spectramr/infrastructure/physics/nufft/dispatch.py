"""The NUFFT a run chose (``data.nufft_backend``), for call sites that take k-space as they find it.

``native`` (the default) and ``cuda`` go through the owner (``nufft_ops``); ``native`` runs the CUDA
kernel on a CUDA tensor and the CPU kernel on a CPU tensor, and raises when the device has no back
end. This module is the narrowing point the owner asks for: trajectories become float32 and k-space
complex64. A backend that cannot serve the data's device raises in the owner (9b).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
from spectramr_io.toeplitz_entries import toeplitz_apply, toeplitz_kernel
from torch import Tensor

from spectramr.infrastructure.physics import nufft_ops
from spectramr.infrastructure.physics.nufft import _checks, _cuda_backend, _native_backend

DEFAULT = _native_backend.NAME


def backend_names() -> tuple[str, ...]:
    """Every name ``data.nufft_backend`` may take: the owner's back ends."""
    return tuple(sorted(nufft_ops._BACKENDS))


def check(backend: str) -> None:
    if backend not in backend_names():
        raise ValueError(f"nufft_backend must be one of {list(backend_names())}, got {backend!r}")


def _resolve(backend: str, device: torch.device) -> str:
    """``native`` follows the data's device to the CUDA kernel; any other name is taken as given."""
    return _cuda_backend.NAME if backend == _native_backend.NAME and device.type == _cuda_backend.DEVICE else backend


def _narrow(data: Tensor, traj: Tensor) -> tuple[Tensor, Tensor]:
    y = data if data.dtype == torch.complex64 else data.to(torch.complex64)
    return y, traj if traj.dtype == torch.float32 else traj.to(torch.float32)


def forward(backend: str, image: Tensor, traj: Tensor, *, norm: str = "none") -> Tensor:
    """``(B, C, H, W)`` images to ``(B, C, M)`` samples."""
    check(backend)
    x, k = _narrow(image, traj)
    return nufft_ops.nufft2(x, k, norm=norm, backend=_resolve(backend, x.device))


def adjoint(
    backend: str, kspace: Tensor, traj: Tensor, im_size: Sequence[int], *, norm: str = "none"
) -> Tensor:
    """``(B, C, M)`` samples at a ``(B, 2, M)`` or ``(2, M)`` trajectory to ``(B, C, H, W)``."""
    check(backend)
    hw = (int(im_size[0]), int(im_size[1]))
    y, k = _narrow(kspace, traj)
    return nufft_ops.nufft2_adjoint(y, k, hw, norm=norm, backend=_resolve(backend, y.device))


def drop_retired_tables(*names: str) -> Callable[..., None]:
    """Load pre-hook for a module that once held its own torchkbnufft objects under ``names``.

    Their buffers were persistent, so checkpoints written before the module routed through this
    dispatch carry ``<name>.*`` keys that a strict load would otherwise reject.
    """

    def hook(state_dict: dict[str, Any], prefix: str, *_args: Any) -> None:
        stale = tuple(f"{prefix}{n}." for n in names)
        for key in [k for k in state_dict if k.startswith(stale)]:
            del state_dict[key]

    return hook


def describe(backend: str, device: torch.device | None = None) -> dict[str, Any]:
    """The NUFFT a run applied, for a provenance stamp: ``declared`` is the knob, ``backend`` what ran.

    The cuda back end adds its libraries and device.
    """
    check(backend)
    applied = backend if device is None else _resolve(backend, device)
    stamp = _cuda_backend.provenance() if applied == _cuda_backend.NAME else {"backend": applied}
    return {"declared": backend, **stamp}


def kernel_identity(backend: str) -> dict[str, Any]:
    """What a product cached from ``backend`` depends on."""
    check(backend)
    return {"nufft": {"backend": backend, "grid_size_factor": 2.0, "numpoints": 6}}


def dcf(backend: str, traj: Tensor, im_size: Sequence[int], *, iterations: int = 10) -> Tensor:
    """Pipe density compensation ``(M,)`` of one ``(2, M)`` trajectory on ``backend``."""
    check(backend)
    hw = tuple(int(s) for s in im_size)
    k = traj if traj.dtype == torch.float32 else traj.to(torch.float32)
    return nufft_ops.nufft2_dcf(k, hw, iterations=iterations, backend=_resolve(backend, k.device))


def prefix_dcf(
    backend: str,
    traj: Tensor,
    im_size: Sequence[int],
    lengths: Tensor,
    *,
    iterations: int = 10,
    normalise: bool = True,
) -> Tensor:
    """Pipe density ``(T, M)`` of each prefix ``traj[:, :lengths[t]]`` of one ``(2, M)`` trajectory.

    Zero past ``lengths[t]``; ``normalise`` divides each row by its mean.
    """
    check(backend)
    hw = _checks.check_im_size(tuple(int(s) for s in im_size))
    k = _checks.check_traj(traj if traj.dtype == torch.float32 else traj.to(torch.float32))
    if k.dim() != 2:
        raise ValueError(f"prefix_dcf takes one (2, M) trajectory, got {tuple(traj.shape)}")
    if not isinstance(iterations, int) or isinstance(iterations, bool) or iterations < 1:
        raise ValueError(f"iterations must be a positive int, got {iterations!r}")
    if lengths.dim() != 1 or lengths.dtype.is_floating_point or lengths.dtype.is_complex:
        raise ValueError(f"lengths must be a 1-D integer tensor, got {lengths.dtype} {tuple(lengths.shape)}")
    if lengths.numel() and not bool(((lengths >= 1) & (lengths <= k.shape[-1])).all()):
        raise ValueError(f"every prefix length must lie in [1, {k.shape[-1]}], got {lengths.tolist()}")
    be = nufft_ops._backend(_resolve(backend, k.device), None, k)
    return be.prefix_dcf(k, lengths.cpu().to(torch.int64), hw, iterations, bool(normalise))


class NormalOperator:
    """``x -> A^H diag(weights) A x`` for one ``(2, M)`` trajectory; picklable, so loaders cache it.

    The Toeplitz embedding is ``spectramr_io``'s: its kernel lives on the trajectory's device and
    the apply runs on the image's, and a device without the op raises.
    """

    def __init__(self, backend: str, traj: Tensor, im_size: Sequence[int], weights: Tensor):
        check(backend)
        w = weights.real if weights.is_complex() else weights
        self.kernel = toeplitz_kernel(traj.to(torch.float32), tuple(int(s) for s in im_size), w.to(torch.float32).reshape(-1))

    def __call__(self, x: Tensor) -> Tensor:
        return toeplitz_apply(self.kernel, x if x.dtype == torch.complex64 else x.to(torch.complex64))
