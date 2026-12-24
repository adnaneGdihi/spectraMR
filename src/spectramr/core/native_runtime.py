"""Run-start configuration of the ``spectramr_io`` runtime: its thread pool and compute backend.

Both are fixed once, before the first native parallel call; the extension raises on a second
call, so each is applied at process start and read back through ``io_backend`` provenance.
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Mapping
from typing import Any

import torch

from spectramr.core import native_extension
from spectramr.core.env_names import (
    SPECTRAMR_IO_BACKEND,
    SPECTRAMR_IO_CBWR,
    SPECTRAMR_IO_MKL_CBWR,
)

BACKENDS = ("rust", "mkl", "auto")
CBWR_BRANCHES = ("avx2", "fastest")
USER = "the native runtime"

logger = logging.getLogger(__name__)
_applied: dict[str, Any] = {"threads": None, "backend": None}


def configure_threads(threads: int) -> bool:
    """Size torch's intra-op pool and the extension's parallel pool to ``threads`` (the
    scheduler's grant for this rank); the one owner of both counts.

    The extension's pool is fixed by its first use; a process that ran a native op before this call keeps its
    size, which is logged and stamped (``applied``: false) rather than raised, since the verbs
    import ``spectramr.main`` lazily.
    """
    if threads < 1:
        raise ValueError(f"native thread count must be >= 1, got {threads!r}")
    with contextlib.suppress(AttributeError):  # a torch build without OpenMP has no setter
        torch.set_num_threads(threads)
    ext = native_extension.extension_for(USER, ["set_num_threads", "num_threads"])
    try:
        ext.set_num_threads(threads)
    except RuntimeError as exc:
        if "already initialised" not in str(exc):
            raise
        logger.warning(
            "native pool keeps %d threads, %d requested: %s", ext.num_threads(), threads, exc
        )
        _applied["threads"] = {"requested": threads, "applied": False}
        return False
    _applied["threads"] = {"requested": threads, "applied": True}
    return True


def resolve_backend(environ: Mapping[str, str] | None = None) -> tuple[str, str] | None:
    """``(backend, cbwr)`` the environment asks for, or ``None`` when it asks for nothing.

    Raises on an unknown value, on a CBWR branch with no backend to apply it to, and on the
    retired ``SPECTRAMR_IO_CBWR``.
    """
    env = os.environ if environ is None else environ
    if SPECTRAMR_IO_CBWR in env:
        raise ValueError(
            f"{SPECTRAMR_IO_CBWR}={env[SPECTRAMR_IO_CBWR]!r} is set, but that name is retired: "
            f"set {SPECTRAMR_IO_MKL_CBWR} instead and unset {SPECTRAMR_IO_CBWR}"
        )
    backend = (env.get(SPECTRAMR_IO_BACKEND) or "").strip()
    cbwr = (env.get(SPECTRAMR_IO_MKL_CBWR) or "").strip()
    if not backend and not cbwr:
        return None
    if not backend:
        raise ValueError(f"{SPECTRAMR_IO_MKL_CBWR}={cbwr!r} needs {SPECTRAMR_IO_BACKEND} to be set")
    if backend not in BACKENDS:
        raise ValueError(f"{SPECTRAMR_IO_BACKEND} must be one of {BACKENDS}, got {backend!r}")
    cbwr = cbwr or CBWR_BRANCHES[0]
    if cbwr not in CBWR_BRANCHES:
        raise ValueError(f"{SPECTRAMR_IO_MKL_CBWR} must be one of {CBWR_BRANCHES}, got {cbwr!r}")
    return backend, cbwr


def configure_backend(environ: Mapping[str, str] | None = None) -> tuple[str, str] | None:
    """Fix the compute backend the environment asks for; the applied pair, or ``None``."""
    asked = resolve_backend(environ)
    if asked is not None:
        native_extension.extension_for(USER, ["set_backend"]).set_backend(*asked)
        _applied["backend"] = {"backend": asked[0], "cbwr": asked[1]}
    return asked


def applied() -> dict[str, Any]:
    """What this process asked of the runtime (``None``: nothing asked), for provenance."""
    return dict(_applied)
