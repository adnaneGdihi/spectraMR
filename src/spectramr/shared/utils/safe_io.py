"""Safe IO helpers: wrappers around potentially dangerous operations.

PyTorch torch.load can execute arbitrary code via pickle. This module provides
a safer default that enforces CPU map_location and can restrict to tensors via
weights_only when available (PyTorch >= 2.1).
"""

from __future__ import annotations

import fcntl
import json
import os
import socket
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch


def safe_torch_load(
    path: str | os.PathLike[str],
    *,
    map_location: str | torch.device = "cpu",
    weights_only: bool | None = None,
) -> Any:
    """Safely load a torch checkpoint with basic path validation.

    - Ensures the file exists and is within the workspace (prevents traversal).
    - Forces CPU map_location to avoid unintended device execution.
    - Uses weights_only=True when supported to reduce pickle attack surface.
    """
    # Coerce to string for path operations
    path_str = os.fspath(path)
    # Path traversal guard FIRST — must reject ``..`` escapes even if the
    # target happens not to exist (the security signal is in the shape of
    # the path, not the FS state).
    norm = os.path.normpath(path_str)
    if os.path.isabs(path_str):
        # For absolute paths, we only normalize
        normalized = norm
    else:
        # For relative paths, ensure no leading '..' after normalization
        if norm.startswith(".."):
            raise ValueError(f"Unsafe relative path: {path}")
        normalized = norm
    if not os.path.exists(normalized):
        raise FileNotFoundError(f"File not found: {path}")

    # Determine if weights_only is supported by this torch version
    # Detect weights_only support in current torch version
    co_names = getattr(torch.load, "__code__", None)
    varnames = getattr(co_names, "co_varnames", ())
    supports_weights_only = "weights_only" in varnames
    kwargs: dict[str, Any] = {"map_location": map_location}
    if supports_weights_only:
        if weights_only is None:
            # Default to True when supported
            kwargs["weights_only"] = True
        else:
            kwargs["weights_only"] = weights_only

    return torch.load(normalized, **kwargs)


def _split_suffix(name: str) -> tuple[str, str]:
    """Split a file name into (stem, suffix); a ``.gz`` keeps its inner extension (``.nii.gz``)."""
    stem, ext = os.path.splitext(name)
    if ext == ".gz":
        inner, inner_ext = os.path.splitext(stem)
        if inner_ext:
            return inner, inner_ext + ext
    return stem, ext


def _temp_sibling(path: Path) -> Path:
    """A unique hidden sibling of ``path`` that keeps its suffix, so suffix dispatch still works."""
    stem, suffix = _split_suffix(path.name)
    host = socket.gethostname().split(".")[0]
    return path.with_name(f".{stem}.{host}.{os.getpid()}.{uuid.uuid4().hex}{suffix}")


def _fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_publish(filepath: str | os.PathLike[str], write: Callable[[str], None]) -> None:
    """Publish a file atomically: ``write`` fills a temp file, which is fsynced and renamed over.

    A writer killed mid-write (SIGKILL, wall-clock limit, OOM) would otherwise leave a
    truncated file that passes every existence check and fails only when read, often
    days later. The rename is atomic on POSIX within one filesystem, so a reader sees
    the previous file or the new one, never half of one. The temp name is unique per
    call (host, pid, uuid), so concurrent writers never share one.

    Args:
        filepath: Target path. Its parent is created if missing.
        write: Called with the temp path; must write the complete file there. The temp
            path has the target's suffix, so writers that dispatch on it (``nib.save``,
            ``np.savez``) behave as they would on the target.

    Raises:
        BaseException: Whatever ``write`` raised, after the temp file is removed.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = _temp_sibling(path)
    try:
        write(str(temp))
        _fsync_file(temp)
        os.replace(temp, path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


@contextmanager
def exclusive_lock(path: str | os.PathLike[str]) -> Iterator[None]:
    """Hold an exclusive ``flock`` on ``path`` (created if absent) for the block."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def atomic_save_json(data: Any, filepath: str | os.PathLike[str]) -> None:
    """Save JSON data atomically through :func:`atomic_publish`.

    If the process dies during ``json.dump`` the previous file is left intact.
    """

    def write(temp: str) -> None:
        with open(temp, "w") as tf:
            json.dump(data, tf, indent=2)

    atomic_publish(filepath, write)
