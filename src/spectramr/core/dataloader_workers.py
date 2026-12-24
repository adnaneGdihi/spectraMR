"""The loader's declared worker knobs, validated once and stamped into provenance (one owner).

Loader workers are threads of the training process (``data/plane/loader.py``), so the start
method and the stall timeout apply to nothing: ``plane_loader_stamp`` records them so.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from spectramr.core.worker_affinity import active_worker_cpus

__all__ = [
    "DEFAULT_MULTIPROCESSING_CONTEXT",
    "DEFAULT_WORKER_TIMEOUT_S",
    "MULTIPROCESSING_CONTEXTS",
    "WorkerOptions",
    "resolve_worker_options",
]

MULTIPROCESSING_CONTEXTS: tuple[str, ...] = ("fork", "forkserver", "spawn")
DEFAULT_MULTIPROCESSING_CONTEXT = "forkserver"
DEFAULT_WORKER_TIMEOUT_S = 1800.0


@dataclass(frozen=True)
class WorkerOptions:
    """The declared start method and stall timeout, and the CPUs the loader threads bind to."""

    multiprocessing_context: str
    worker_timeout_s: float
    worker_affinity_cpus: tuple[int, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_worker_options(multiprocessing_context: str, worker_timeout_s: float) -> WorkerOptions:
    """Validate the two loader knobs; raise on anything unknown.

    Raises:
        ValueError: the context is not one of :data:`MULTIPROCESSING_CONTEXTS`, or the
            timeout is negative or NaN.
    """
    if multiprocessing_context not in MULTIPROCESSING_CONTEXTS:
        raise ValueError(
            f"data.loader.multiprocessing_context must be one of {MULTIPROCESSING_CONTEXTS}, "
            f"got {multiprocessing_context!r}"
        )
    if not worker_timeout_s >= 0:
        raise ValueError(
            f"data.loader.worker_timeout_s must be >= 0 (0 disables it), got {worker_timeout_s!r}"
        )
    return WorkerOptions(multiprocessing_context, float(worker_timeout_s), active_worker_cpus())
