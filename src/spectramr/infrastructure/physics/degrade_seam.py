"""The one seam between a torch batch and spectramr_io's degradations, host and CUDA.

``degrade_axis`` and ``degrade_chain`` run on ``x.device``: a CPU tensor goes to the host kernels
(``degrade_into`` / ``DegradationChain``), a CUDA tensor to ``spectramr_io.gpu``. ``x`` is never
copied across devices, nothing falls back, and nothing here is differentiable: a tensor that
requires grad is refused, because the native kernels have no backward.

Tensor ``inputs`` reach spectramr_io as host NumPy arrays on both backends: it takes no tensors
and stores inputs on the host. On CUDA that is one device-to-host sync per tensor input per call.
"""

from __future__ import annotations

import functools
import threading
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import torch

from spectramr.core import native_extension
from spectramr.core.io_device import IO_DEVICE_TYPES

__all__ = [
    "DEVICE_TYPES",
    "VOLUME_ONLY_AXES",
    "UnsupportedDegradationError",
    "chain_requirements",
    "degrade_axis",
    "degrade_chain",
    "degrade_provenance",
    "degrade_twin",
    "degrade_volume_axis",
    "stamp_twin_route",
]

_native = native_extension.extension_submodule(
    "degradation seam", "_native",
    ("degrade_into", "degrade_twin_into", "degrade_volume_into", "degrade_chain_requirements",
     "quantile_rank_rule", "degrade_volume_table", "gpu_degrade_ops"),
)
# The wheel's volume table is the one owner of which axes have a volume realisation.
_VOLUME_PORTED, _VOLUME_UNPORTED = (frozenset(axes) for axes in _native.degrade_volume_table())
# The device-op table is the one slice-kernel listing a release wheel exports.
_SLICE_PORTED = frozenset(a for s, a in _native.gpu_degrade_ops() if s == "physics_registry")
#: Axes with no 2-D slice kernel: refused on a slice batch, run by :func:`degrade_volume_axis`.
VOLUME_ONLY_AXES = _VOLUME_PORTED - _SLICE_PORTED
_chain = native_extension.extension_submodule("degradation seam", "degradation_chain")


@functools.cache
def _cuda_submodule(name: str, symbol: str) -> Any:
    # Resolved once per process: the lookup and import are the same on every CUDA call.
    return native_extension.extension_submodule("degradation seam (cuda)", name, (symbol,))


DEVICE_TYPES = IO_DEVICE_TYPES
_lock = threading.Lock()
_ledger: dict[str, dict[str, Any]] = {}


class UnsupportedDegradationError(ValueError):
    """The request names an axis, mode, device or dtype spectramr_io does not run."""


def degrade_provenance() -> dict[str, dict[str, Any]]:
    """The last call per ``source/axis`` (or chain), for the run's provenance block."""
    with _lock:
        return {k: dict(v) for k, v in _ledger.items()}


@functools.cache
def _quantile_rank_rule() -> Any:
    return _native.quantile_rank_rule()


def _stamp(key: str, record: dict[str, Any]) -> None:
    record["quantile_rank_rule"] = _quantile_rank_rule()
    with _lock:
        _ledger[key] = record


def _backend(x: torch.Tensor) -> str:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
    if x.device.type not in DEVICE_TYPES:
        raise UnsupportedDegradationError(
            f"degradation has no {x.device.type!r} backend; spectramr_io runs on cpu and cuda"
        )
    if x.dtype not in (torch.complex64, torch.float32):
        raise UnsupportedDegradationError(f"x must be complex64 or float32, got {x.dtype}")
    if x.dim() != 4:
        raise UnsupportedDegradationError(
            f"x must be a (B, C, H, W) slice batch, got {tuple(x.shape)}; volume and "
            "multislice modes have no spectramr_io kernel"
        )
    if x.requires_grad:
        raise RuntimeError("degradation is not differentiable: x requires grad")
    return x.device.type


def _refuse_volume_axes(axes: Iterable[str]) -> None:
    refused = sorted(set(axes) & VOLUME_ONLY_AXES)
    if refused:
        raise UnsupportedDegradationError(
            f"{refused} are volume-only axes with no spectramr_io slice kernel; refused by name"
        )


def _inputs(inputs: Mapping[str, Any] | None, backend: str) -> dict[str, Any] | None:
    if not inputs:
        return None
    out: dict[str, Any] = {}
    for key, value in inputs.items():
        if isinstance(value, torch.Tensor):
            if value.requires_grad:
                raise RuntimeError(f"degradation input {key!r} requires grad")
            if backend == "cpu" and value.device.type != "cpu":
                raise UnsupportedDegradationError(
                    f"input {key!r} is on {value.device}, x is on cpu"
                )
            value = value.detach().contiguous().cpu().numpy()
        out[key] = value
    return out


def degrade_axis(
    source: str,
    axis: str,
    x: torch.Tensor,
    theta: float,
    master: int,
    *,
    options: Mapping[str, Any] | None = None,
    inputs: Mapping[str, Any] | None = None,
    pool: str | None = None,
) -> torch.Tensor:
    """``(source, axis)`` at ``theta`` on the ``(B, C, H, W)`` batch ``x``, on ``x``'s device."""
    _refuse_volume_axes((axis,))
    backend = _backend(x)
    xc = x.detach().contiguous()
    opts = dict(options) if options else None
    inp = _inputs(inputs, backend)
    if backend == "cpu":
        out = torch.empty_like(xc)
        extra = {} if pool is None else {"pool": pool}
        _native.degrade_into(
            source, axis, xc.numpy(), out.numpy(), float(theta), int(master),
            options=opts, inputs=inp, **extra,
        )  # fmt: skip
    else:
        out = _cuda_submodule("gpu", "degrade").degrade(
            source, axis, xc, float(theta), int(master), options=opts, inputs=inp, pool=pool
        )
    _stamp(
        f"{source}/{axis}",
        {"backend": backend, "source": source, "axis": axis, "theta": float(theta),
         "master_seed": int(master)},
    )  # fmt: skip
    return out


def degrade_volume_axis(
    axis: str,
    x: torch.Tensor,
    theta: float,
    master: int,
    geometry: Mapping[str, Any],
    *,
    options: Mapping[str, Any] | None = None,
    inputs: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    """Volume axis ``axis`` on the ``(B, C, D, H, W)`` batch ``x``, on ``x``'s device.

    ``geometry`` holds the acquisition fields (``AcquisitionGeometry.to_meta()``); the output has
    ``x``'s dtype.
    """
    if axis in _VOLUME_UNPORTED or axis not in _VOLUME_PORTED:
        raise UnsupportedDegradationError(
            f"{axis!r} has no volume realisation in spectramr_io; ported: {sorted(_VOLUME_PORTED)}"
        )
    if not isinstance(x, torch.Tensor) or x.dim() != 5:
        raise UnsupportedDegradationError(
            f"{axis}: x must be a (B, C, D, H, W) tensor, got {getattr(x, 'shape', type(x))}"
        )
    backend = _backend(x[:, :, 0])
    xc = x.detach().contiguous()
    opts = dict(options) if options else None
    inp = _inputs(inputs, backend)
    if backend == "cpu":
        out = torch.empty_like(xc)
        _native.degrade_volume_into(
            axis, xc.numpy(), out.numpy(), float(theta), int(master), dict(geometry),
            options=opts, inputs=inp,
        )  # fmt: skip
    else:
        out = _cuda_submodule("gpu_volume", "degrade_volume").degrade_volume(
            axis, xc, float(theta), int(master), dict(geometry), options=opts, inputs=inp
        )
    _stamp(
        f"physics_registry/{axis}",
        {"backend": backend, "source": "physics_registry", "axis": axis, "theta": float(theta),
         "master_seed": int(master), "mode": str(geometry.get("mode"))},
    )  # fmt: skip
    return out


def degrade_chain(
    links: Any,
    x: torch.Tensor,
    master: int,
    *,
    inputs: Mapping[str, Any] | None = None,
    requirements: Iterable[str] = (),
) -> torch.Tensor:
    """The compound ``links`` on ``x``; float32 magnitude, ``x``'s shape and device.

    ``links`` is a ``DegradationChain`` (the host fitter's object) or ``(axis, theta)`` pairs.
    A chain carrying ``requirements`` needs them passed again for the CUDA path.
    """
    backend = _backend(x)
    requirements = tuple(requirements)
    if isinstance(links, _chain.DegradationChain):
        chain = links
    else:
        pairs: Sequence[tuple[str, float]] = [(str(a), float(t)) for a, t in links]
        _refuse_volume_axes(a for a, _ in pairs)
        chain = _chain.DegradationChain([_chain.ChainLink(a, t) for a, t in pairs], requirements)
    xc = x.detach().contiguous()
    inp = _inputs(inputs, backend)
    if backend == "cpu":
        out = torch.from_numpy(chain.apply(xc.numpy(), seed=int(master), inputs=inp))
    else:
        out = _cuda_submodule("gpu_chain", "degrade_chain").degrade_chain(
            list(zip(chain.axes, chain.thetas, strict=True)), xc, int(master),
            inputs=inp, requirements=requirements,
        )  # fmt: skip
    _stamp(
        "chain:" + ",".join(chain.axes),
        {"backend": backend, "source": "physics_registry", "axes": list(chain.axes),
         "thetas": list(chain.thetas), "master_seed": int(master)},
    )  # fmt: skip
    return out


def chain_requirements(axes: Iterable[str]) -> dict[str, str]:
    """``axis -> input`` the chain demands of its caller, read off the live native registry.

    A caller passes these names to ``DegradationChain(..., requirements=...)`` (or ``degrade_chain``)
    once it holds the input, so a missing one raises at construction, never at apply time.
    """
    wanted = set(axes)
    return {a: r for a, r in _native.degrade_chain_requirements() if a in wanted}


def degrade_twin(
    x: torch.Tensor, stages: Any, levels: Mapping[str, Any], master: int
) -> torch.Tensor:
    """The twin's native stages on the ``(B, C, H, W)`` complex64 batch ``x``, on ``x``'s device."""
    backend = _backend(x)
    if not x.is_complex():
        raise UnsupportedDegradationError(f"the native twin runs complex64; got {x.dtype}")
    xc = x.detach().contiguous()
    if backend == "cpu":
        out = torch.empty_like(xc)
        _native.degrade_twin_into(xc.numpy(), out.numpy(), list(stages), dict(levels), int(master))
    else:
        out = _cuda_submodule("gpu_twin", "degrade_twin").degrade_twin(
            xc, list(stages), dict(levels), int(master)
        )
    _stamp(
        "twin",
        {"backend": backend, "route": "native", "stages": [s for s, _ in stages],
         "master_seed": int(master)},
    )  # fmt: skip
    return out


def stamp_twin_route(reason: str) -> None:
    """Record that the twin ran on torch, and why (the native twin did not serve the call)."""
    _stamp("twin", {"route": "torch", "reason": reason})
