"""The CUDA NUFFT back end: the only module that calls ``spectramr_io``'s ``nufft2d_cuda_*``.

Inputs are validated CUDA tensors on one device (``nufft_ops`` has done that). Every kernel and the
cuFFT pass run on torch's current stream into torch-allocated buffers, so nothing synchronises the
host. cuFFT and NVRTC are opened from the files torch itself uses, so the process holds one of each.
"""

from __future__ import annotations

import importlib.util
from collections import OrderedDict
from functools import cache
from pathlib import Path
from threading import Lock
from types import ModuleType

import torch
from torch import Tensor

from spectramr.core.device_backend import backend_for
from spectramr.core.device_backend.cuda import CudaBackend
from spectramr.core.native_extension import extension_for, extension_version

NAME = DEVICE = CudaBackend.device_type
_CUDA = backend_for(DEVICE)
_SYMBOLS = (
    "nufft2d_cuda_init",
    "nufft2d_cuda_libraries",
    "nufft2d_cuda_plan_layout",
    "nufft2d_cuda_plan",
    "nufft2d_cuda_apply",
    "nufft2d_cuda_work_bytes",
    "nufft2d_cuda_contexts",
    "nufft2d_cuda_dcf_scratch_bytes",
    "nufft2d_cuda_prefix_dcf",
)
# (pip package torch's CUDA libraries come from, file stem)
_LIBS = (("nvidia.cufft", "libcufft"), ("nvidia.cuda_nvrtc", "libnvrtc"))


def _mapped(stem: str) -> set[str]:
    try:
        with open("/proc/self/maps") as fh:
            return {ln.split()[-1] for ln in fh if f"/{stem}.so." in ln}
    except OSError:
        return set()


def _torch_library(package: str, stem: str) -> str:
    """The copy torch has mapped, else the one its ``nvidia`` wheel ships; never a system copy."""
    mapped = _mapped(stem)
    if len(mapped) > 1:
        raise RuntimeError(
            f"the NUFFT cuda backend found {len(mapped)} {stem} copies mapped: {sorted(mapped)}"
        )
    if mapped:
        return mapped.pop()
    spec = importlib.util.find_spec(package)
    hits = []
    if spec is not None and spec.submodule_search_locations:
        hits = sorted(Path(next(iter(spec.submodule_search_locations)), "lib").glob(f"{stem}.so.*"))
    if not hits:
        raise ImportError(
            f"the NUFFT cuda backend needs torch's {stem} ({package}), which is not installed"
        )
    return str(hits[0])


def _have_device() -> bool:
    return _CUDA.is_available()


@cache  # a failed lookup raises and is not cached
def _ext() -> ModuleType:
    ext = extension_for("nufft2/nufft2_adjoint on a CUDA tensor (backend='cuda')", _SYMBOLS)
    if not _have_device():
        raise RuntimeError("the NUFFT cuda backend needs a CUDA device and torch sees none")
    _CUDA.init()
    ext.nufft2d_cuda_init(*(_torch_library(p, s) for p, s in _LIBS))
    return ext


def _stream(t: Tensor) -> int:
    return _CUDA.stream_handle(t.device)


def _plan(ext: ModuleType, traj: Tensor, h: int, w: int) -> Tensor:
    m = traj.shape[-1]
    buf = torch.empty(
        ext.nufft2d_cuda_plan_layout(m, h, w)["bytes"], dtype=torch.uint8, device=traj.device
    )
    ext.nufft2d_cuda_plan(
        traj.device.index, _stream(traj), traj.data_ptr(), m, h, w, buf.data_ptr()
    )
    return buf


# Recent plans, oldest first: key -> (trajectory, plan, bytes held). The entry holds its trajectory,
# so the address in the key cannot be reused by another tensor while the entry lives.
_PLANS: OrderedDict[tuple[int, ...], tuple[Tensor, Tensor, int]] = OrderedDict()
_PLANS_MAX_BYTES = 128 << 20
_PLANS_LOCK = Lock()  # autograd runs the backward on its own thread per device


def _planned(ext: ModuleType, traj: Tensor, h: int, w: int) -> Tensor:
    """The plan of ``traj``, reused while the tensor is unchanged (its version counter) and the
    stream is the one it was built on. An inference tensor counts no versions, so it is replanned."""
    if traj.is_inference():
        return _plan(ext, traj, h, w)
    key = (
        traj.device.index, _stream(traj), traj.data_ptr(), traj._version, traj.shape[-1], *traj.stride(), h, w,
    )  # fmt: skip
    with _PLANS_LOCK:
        if key in _PLANS:
            _PLANS.move_to_end(key)
            return _PLANS[key][1]
        plan = _plan(ext, traj, h, w)
        _PLANS[key] = (traj.detach(), plan, plan.numel() + traj.untyped_storage().nbytes())
        while sum(e[2] for e in _PLANS.values()) > _PLANS_MAX_BYTES:
            _PLANS.popitem(last=False)
        return plan


def _apply(
    adjoint: bool, src: Tensor, traj: Tensor, out: Tensor, h: int, w: int, weights: Tensor | None
) -> None:
    ext = _ext()
    m = traj.shape[-1]
    items = src.numel() // (m if adjoint else h * w)
    plan = _planned(ext, traj, h, w)
    grid = torch.empty((items, 2 * h, 2 * w), dtype=torch.complex64, device=src.device)
    wp = 0 if weights is None else weights.data_ptr()
    # cuFFT's work area comes from torch's allocator, not the extension's per-stream cache.
    work = torch.empty(
        ext.nufft2d_cuda_work_bytes(src.device.index, h, w, items), dtype=torch.uint8, device=src.device
    )
    ext.nufft2d_cuda_apply(
        adjoint, src.device.index, _stream(src), plan.data_ptr(), m, h, w,
        src.data_ptr(), out.data_ptr(), grid.data_ptr(), items, weights=wp, sorted=True,
        work=work.data_ptr(), work_bytes=work.numel(),
    )  # fmt: skip


def forward(image: Tensor, traj: Tensor, out: Tensor, threads: int | None = None) -> None:
    """``image`` ``(..., H, W)`` into ``out`` ``(..., M)``; ``traj`` ``(2, M)``; no ``threads``."""
    _apply(False, image, traj, out, image.shape[-2], image.shape[-1], None)


def adjoint(
    samples: Tensor,
    traj: Tensor,
    out: Tensor,
    weights: Tensor | None,
    threads: int | None = None,
) -> None:
    """``samples`` ``(..., M)`` (times ``weights``) into ``out`` ``(..., H, W)``, sorted."""
    _apply(True, samples, traj, out, out.shape[-2], out.shape[-1], weights)


def dcf(traj: Tensor, im_size: tuple[int, int], iterations: int) -> Tensor:
    raise NotImplementedError(
        "the NUFFT cuda backend has no density compensation; compute it once with "
        "nufft2_dcf(traj.cpu(), ..., backend='native') and move the (M,) weights to the device"
    )


def prefix_dcf(
    traj: Tensor, lengths: Tensor, im_size: tuple[int, int], iterations: int, normalise: bool
) -> Tensor:
    """Pipe-Menon density of each prefix ``traj[:, :lengths[t]]``, ``(T, M)`` float32, on the device."""
    ext = _ext()
    (h, w), m, rungs = im_size, traj.shape[-1], lengths.numel()
    plan = _plan(ext, traj, h, w)
    scratch = torch.empty(
        ext.nufft2d_cuda_dcf_scratch_bytes(h, w, m, rungs), dtype=torch.uint8, device=traj.device
    )
    out = torch.empty((rungs, m), dtype=torch.float32, device=traj.device)
    ext.nufft2d_cuda_prefix_dcf(
        traj.device.index, _stream(traj), traj.data_ptr(), m, h, w, [int(n) for n in lengths],
        iterations, plan.data_ptr(), scratch.data_ptr(), out.data_ptr(), normalise,
    )  # fmt: skip
    return out


def provenance() -> dict[str, object]:
    """What the backend runs on, for the run's provenance; resolves the extension if it has not."""
    ext = _ext()
    cufft, nvrtc, cufft_version, nvrtc_version = ext.nufft2d_cuda_libraries()
    current, primary, _ = ext.nufft2d_cuda_contexts(torch.accelerator.current_device_index())
    return {
        "backend": NAME,
        "spectramr_io": extension_version(),
        "device": _CUDA.device_name(),
        "capability": list(_CUDA.device_capability()),
        "context": {"current": current, "primary": primary},
        "cufft": cufft,
        "cufft_version": cufft_version,
        "nvrtc": nvrtc,
        "nvrtc_version": list(nvrtc_version),
    }
