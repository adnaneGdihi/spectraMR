"""``data.loader.worker_affinity``: pin loader threads to the CPUs local to the run's GPU.

``SubjectsLoader`` hands the CPUs armed here to each native pass, whose worker threads bind to
them before their first read, so a batch's pages land on the GPU's NUMA node.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from spectramr.core import native_extension
from spectramr.core.device_backend import backend_for

if TYPE_CHECKING:
    import torch

__all__ = [
    "WORKER_AFFINITY_MODES",
    "active_worker_cpus",
    "arm_worker_affinity",
    "resolve_worker_affinity",
]

logger = logging.getLogger(__name__)

WORKER_AFFINITY_MODES: tuple[str, ...] = ("none", "gpu_local")
USER = "data.loader.worker_affinity"

_active: tuple[int, ...] = ()


def resolve_worker_affinity(mode: str, device: str | int | torch.device | None) -> tuple[int, ...]:
    """The CPUs workers are pinned to under ``mode``; ``()`` for ``none``.

    Raises:
        ValueError: ``mode`` is not one of :data:`WORKER_AFFINITY_MODES`.
        RuntimeError: ``gpu_local`` without an accelerator device, or no CPU local to it.
        ImportError: ``gpu_local`` with an ``spectramr_io`` build lacking ``gpu_local_cpus``.
    """
    if mode not in WORKER_AFFINITY_MODES:
        raise ValueError(
            f"data.loader.worker_affinity must be one of {WORKER_AFFINITY_MODES}, got {mode!r}"
        )
    if mode == "none":
        return ()
    import torch

    dev = torch.device(device) if device is not None else None
    backend = backend_for(dev) if dev is not None else None
    if dev is None or backend is None or not backend.is_accelerator:
        raise RuntimeError(
            f"data.loader.worker_affinity=gpu_local needs an accelerator device, got {device!r}; "
            "set it to 'none' for a CPU run"
        )
    ext = native_extension.extension_for(USER, ["gpu_local_cpus"])
    cpus = tuple(int(c) for c in ext.gpu_local_cpus(backend.device(dev.index)))
    if not cpus:
        raise RuntimeError(f"no allowed CPU is local to {dev}; workers cannot be pinned to it")
    return cpus


def arm_worker_affinity(mode: str, device: str | int | torch.device | None) -> tuple[int, ...]:
    """Resolve and arm the run's worker affinity; called once after the device is resolved."""
    global _active
    _active = resolve_worker_affinity(mode, device)
    if _active:
        logger.info("[DataLoader] workers pinned to GPU-local CPUs %s", list(_active))
    return _active


def active_worker_cpus() -> tuple[int, ...]:
    return _active
