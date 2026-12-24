"""Process-group backend resolution.

``config.parallel.backend`` existed, was documented as the backend selector, and
was **read by nothing**. ``setup_distributed`` took its value from the
``train-distributed --backend`` CLI flag instead -- and because that flag carried
``default="nccl"``, "the user asked for nccl" and "argparse filled it in" were
indistinguishable. There was no way for the YAML value to win, which is why it
never did (#621 F3).

Precedence, highest first:

1. ``--backend`` **when the user actually typed it** (the flag's default is now
   ``None``, which is what makes this distinguishable at all).
2. ``config.parallel.backend`` — the SSOT.
3. The schema default.

Returns the source alongside the value so provenance can record *why* a run used
what it used, rather than only what.
"""

from __future__ import annotations

import logging
from typing import Any, get_args

from spectramr.config.schemas.base import DistBackend
from spectramr.core.device_backend import backend_for

logger = logging.getLogger(__name__)

__all__ = ["resolve_distributed_backend"]

#: Backends that run on every device type. Any other backend is native to one device type (``nccl``
#: is CUDA's) and fails at the first collective, long after startup, on another one.
_PORTABLE = frozenset({"gloo", "mpi"})


#: The names the schema accepts for ``parallel.backend``: the one list, not a second copy.
_KNOWN = frozenset(get_args(DistBackend))


def _known_backend(name: str, where: str) -> str:
    """``name`` lower-cased, or a refusal: torch treats the spelling as case-insensitive and an
    unknown name would otherwise surface only when the group is created."""
    lowered = str(name).lower()
    if lowered not in _KNOWN:
        raise ValueError(
            f"{where}={name!r} is not a process-group backend. Choose from: {sorted(_KNOWN)}."
        )
    return lowered


def runs_on_device(backend: str) -> bool:
    """Whether ``backend`` is tied to a device (NCCL): its rank must select and bind one before the
    group exists. A portable backend (gloo, mpi) runs on the host and rejects a ``device_id``."""
    return backend.lower() not in _PORTABLE


def resolve_distributed_backend(
    config: Any,
    cli_backend: str | None = None,
    *,
    device: Any = None,
) -> tuple[str, str]:
    """Resolve the process-group backend.

    Args:
        config: ``TrainingSettings``.
        cli_backend: ``--backend`` as typed, or ``None`` when not passed.
        device: Resolved device, checked for the nccl/CPU contradiction.

    Returns:
        ``(backend, source)`` with ``source`` in ``{"cli", "config", "device"}``; ``"device"``
        means nothing declared one, so the resolved device's native backend is used.
    """
    parallel = getattr(config, "parallel", None)

    declared = getattr(parallel, "backend", None)
    if cli_backend:
        backend, source = _known_backend(cli_backend, "--backend"), "cli"
    elif declared is not None:
        backend, source = _known_backend(declared, "parallel.backend"), "config"
    else:
        backend, source = None, "default"

    if backend is None and device is None:
        raise ValueError(
            "No process-group backend was declared (--backend, parallel.backend) and no device "
            "was given to take its native one from. Pass the run's device, or declare a backend."
        )
    if device is not None:
        device_backend = backend_for(device)
        native = device_backend.collective_backend()
        if backend is None:
            # Nothing declared a backend: the device's own is the right one, never a CUDA default.
            backend, source = native, "device"
        elif backend not in _PORTABLE and backend != native:
            raise ValueError(
                f"parallel.backend={backend!r} (from {source}) is not a collective backend for "
                f"a {device_backend.device_type!r} device, whose native one is {native!r}. Use "
                f"backend: {native!r} or 'gloo'. A device-specific backend on the wrong device "
                "does not degrade -- it fails at the first collective, long after the run "
                "reports a successful start."
            )

    logger.info("[Parallel] process-group backend=%s (source=%s)", backend, source)
    return backend, source
