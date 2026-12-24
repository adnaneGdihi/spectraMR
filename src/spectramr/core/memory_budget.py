"""The one owner of the per-process GPU memory cap and of "what fits in memory".

``apply_gpu_memory_cap`` is called once per run by :func:`spectramr.bootstrap.build_container`
on the resolved device. ``memory_budget_bytes`` and ``max_fitting`` are the API a size
resolver (for example ``data.sampling.patch_size: auto``) calls to pick the largest size
whose cost fits. The cost model belongs to the caller; nothing here guesses bytes per sample.

Devices resolve through :mod:`spectramr.core.compute_device`, so asking for a budget on a
host without CUDA raises :class:`AcceleratorRequiredError` unless the user dictated CPU.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING

from spectramr.core.compute_device import resolve_torch_device
from spectramr.core.device_backend import backend_for
from spectramr.core.env_names import SPECTRAMR_GPU_MEMORY_FRACTION

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

#: The cap every train run applied before this module existed (bootstrap's memory service).
DEFAULT_GPU_MEMORY_FRACTION = 0.9


class MemoryBudgetError(RuntimeError):
    """No candidate size fits the memory budget."""


def _check_fraction(fraction: float, *, source: str) -> float:
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"{source} must be in (0, 1], got {fraction}")
    return fraction


def resolve_gpu_memory_fraction(environ: Mapping[str, str] | None = None) -> float:
    """Return the per-process GPU memory fraction: ``SPECTRAMR_GPU_MEMORY_FRACTION`` or 0.9.

    Raises:
        ValueError: The variable is set but is not a float in (0, 1].
    """
    env = os.environ if environ is None else environ
    raw = env.get(SPECTRAMR_GPU_MEMORY_FRACTION)
    if raw is None:
        return DEFAULT_GPU_MEMORY_FRACTION
    try:
        fraction = float(raw)
    except ValueError:
        raise ValueError(
            f"{SPECTRAMR_GPU_MEMORY_FRACTION} must be a float in (0, 1], got {raw!r}"
        ) from None
    return _check_fraction(fraction, source=SPECTRAMR_GPU_MEMORY_FRACTION)


def _resolve(device: torch.device | str | None, pipeline: str) -> torch.device:
    """Resolve under the accelerated-run contract; a bare ``cuda`` gets the current index."""
    import torch

    spec = None if device is None else str(device)
    if spec is not None and spec.strip().lower() == "cpu":
        # Already dictated and already warned about by whoever resolved it.
        return torch.device("cpu")
    decision = resolve_torch_device(spec, pipeline=pipeline, source="memory_budget")
    dev = torch.device(decision.device)
    backend = backend_for(dev)
    if backend.is_accelerator and dev.index is None:
        # set_per_process_memory_fraction refuses an index-less device.
        dev = torch.device(backend.device_type, backend.current_index())
    return dev


def apply_gpu_memory_cap(
    device: torch.device | str | None,
    *,
    pipeline: str = "train",
    limit_bytes: int | None = None,
) -> float | None:
    """Cap this process's CUDA caching allocator on ``device`` and return the fraction.

    ``limit_bytes`` can only tighten the cap: the fraction applied is the smaller of
    :func:`resolve_gpu_memory_fraction` and ``limit_bytes / total``. Returns ``None``
    without touching anything when the resolved device is not CUDA.

    Raises:
        ValueError: ``limit_bytes`` is not positive.
    """
    if limit_bytes is not None and limit_bytes <= 0:
        raise ValueError(f"limit_bytes must be positive, got {limit_bytes}")
    dev = _resolve(device, pipeline)
    backend = backend_for(dev)
    if not backend.reports_memory:
        return None
    total = backend.total_memory(dev)
    fraction = resolve_gpu_memory_fraction()
    if limit_bytes is not None:
        fraction = min(fraction, limit_bytes / total)
    backend.set_memory_fraction(fraction, dev)
    total_gib = total / 2**30
    logger.info(
        "[MEMORY] per-process GPU cap %.0f%% of %.1f GiB on %s (via %s, default %.2f)",
        100 * fraction,
        total_gib,
        dev,
        SPECTRAMR_GPU_MEMORY_FRACTION,
        DEFAULT_GPU_MEMORY_FRACTION,
    )
    return fraction


def memory_budget_bytes(
    device: torch.device | str | None,
    *,
    pipeline: str = "train",
    fraction: float | None = None,
) -> int:
    """Bytes this process may still allocate on ``device`` right now.

    On CUDA it is the smaller of two headrooms: what the cap ``fraction * total`` still
    allows above the live allocations, and what the device has free plus the blocks this
    process has cached but not handed out. ``fraction`` can only tighten the cap the
    allocator enforces (:func:`resolve_gpu_memory_fraction`); a larger value is clamped to
    it. On a user-dictated CPU it is ``fraction`` of the host's available RAM.

    Args:
        device: A device or spec (``"auto"``, ``"cuda:1"``, ``"cpu"``); ``None`` means auto.
        pipeline: Pipeline name for the accelerated-run contract.
        fraction: Share of the device (or host RAM) to budget; defaults to
            :func:`resolve_gpu_memory_fraction`.

    Raises:
        AcceleratorRequiredError: No accelerator and the user did not dictate CPU.
        ValueError: ``fraction`` is outside (0, 1], or the device type has no memory query.
    """
    dev = _resolve(device, pipeline)
    cap = resolve_gpu_memory_fraction()
    fraction = cap if fraction is None else _check_fraction(fraction, source="fraction")

    backend = backend_for(dev)
    if backend.reports_memory:
        free, total = backend.mem_get_info(dev)
        allocated = int(backend.memory_allocated(dev))
        reserved = int(backend.memory_reserved(dev))
        cap_headroom = int(min(fraction, cap) * total) - allocated
        device_headroom = int(free) + (reserved - allocated)
        return max(0, min(cap_headroom, device_headroom))
    if dev.type == "cpu":
        import psutil

        return int(fraction * psutil.virtual_memory().available)
    raise ValueError(f"no memory query for device type {dev.type!r}")


def max_fitting(
    candidates: Iterable[int],
    cost_bytes: Callable[[int], int],
    budget_bytes: int,
) -> int:
    """Return the largest candidate whose ``cost_bytes`` fits in ``budget_bytes``.

    Candidates are tried in ascending order and the search stops at the first that does
    not fit, so ``cost_bytes`` must be non-decreasing in the candidate and is never called
    on a size above the first failure (a measuring cost function may OOM there).

    Raises:
        ValueError: ``candidates`` is empty.
        MemoryBudgetError: Even the smallest candidate does not fit.
    """
    ordered = sorted(set(candidates))
    if not ordered:
        raise ValueError("max_fitting needs at least one candidate")
    best: int | None = None
    for size in ordered:
        cost = cost_bytes(size)
        if cost > budget_bytes:
            break
        best = size
    if best is None:
        raise MemoryBudgetError(
            f"smallest candidate {ordered[0]} needs {cost} bytes; budget is {budget_bytes}"
        )
    return best
