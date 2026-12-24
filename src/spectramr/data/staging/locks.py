"""flock primitives: the per-user eviction rwlock, per-file copy locks, and per-set leases.

Lock order is fixed to avoid cycles: the gate, the eviction rwlock (shared by stagers, exclusive
by the evictor), then a per-file lock, and the evictor only ever *tries* per-file locks. A set's
lease is held shared for the life of the process that staged the set; eviction takes it
exclusively with LOCK_NB, so a live set is never removed under a reader. A process therefore holds
one fd per set it staged, not one per file.
"""

from __future__ import annotations

import fcntl
import os
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path

from .layout import EVICT_LOCK, GATE_LOCK, copy_lock_path, set_files

# set key -> open fd holding LOCK_SH on that set's lease. Released when the process exits.
_LEASES: dict[str, int] = {}
_LEASE_MUTEX = threading.Lock()
_POLL_S = 0.02


def _open(path: Path) -> int:
    return os.open(path, os.O_RDWR | os.O_CREAT, 0o600)


class StopRequested(Exception):  # noqa: N818 - a request, not a fault
    """The run ended while a copy thread waited."""


def _hold(path: Path, op: int, stopped: Callable[[], bool] | None) -> int:
    """An fd holding ``flock(path, op)``. With ``stopped``, polls so that a stop ends the wait."""
    fd = _open(path)
    try:
        while stopped is not None:
            try:
                fcntl.flock(fd, op | fcntl.LOCK_NB)
                return fd
            except BlockingIOError:
                if stopped():
                    raise StopRequested from None
                time.sleep(_POLL_S)
        fcntl.flock(fd, op)
        return fd
    except BaseException:
        os.close(fd)
        raise


@contextmanager
def locked(path: Path, op: int, stopped: Callable[[], bool] | None = None) -> Iterator[None]:
    """Hold ``flock(path, op)`` for the block; waits until granted, or until ``stopped()``."""
    fd = _hold(path, op, stopped)
    try:
        yield
    finally:
        os.close(fd)  # closing the fd releases the lock


@contextmanager
def _through_gate(
    stage: Path, op: int, stopped: Callable[[], bool] | None = None
) -> Iterator[None]:
    """The eviction lock, taken while holding the gate.

    Shared holds that overlap would keep an exclusive waiter out for ever. The evictor waits
    inside the gate, so no new copy starts until it is done.
    """
    with locked(stage / GATE_LOCK, fcntl.LOCK_EX, stopped):
        fd = _hold(stage / EVICT_LOCK, op, stopped)
    try:
        yield
    finally:
        os.close(fd)


def try_lock(path: Path) -> int | None:
    """An fd holding LOCK_EX on ``path``, or ``None`` if another holder has it. Caller closes."""
    fd = _open(path)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    return fd


def copy_region(
    stage: Path, stopped: Callable[[], bool] | None = None
) -> AbstractContextManager[None]:
    """Stagers hold this shared while they lease a set, and again for each file they copy."""
    return _through_gate(stage, fcntl.LOCK_SH, stopped)


def exclusive(stage: Path) -> AbstractContextManager[None]:
    """The evictor holds this exclusive: no copy or lease acquisition is in flight.

    It waits for the files being copied when it asks, one per copy thread on the node.
    """
    return _through_gate(stage, fcntl.LOCK_EX)


def copy_lock(
    stage: Path, dest: Path, stopped: Callable[[], bool] | None = None
) -> AbstractContextManager[None]:
    """Exclusive while ``dest`` is being copied; serialises copiers of one file."""
    return locked(copy_lock_path(stage, dest), fcntl.LOCK_EX, stopped)


def _write_manifest(manifest: Path, members: list[Path]) -> None:
    tmp = manifest.with_name(f"{manifest.name}.tmp.{os.getpid()}")
    tmp.write_text("".join(f"{m}\n" for m in members))
    os.replace(tmp, manifest)


def acquire_set_lease(stage: Path, key: str, members: list[Path]) -> None:
    """Hold the set's lease shared for the process lifetime, and record its members.

    The lease is the set's LRU clock (touched on every call). The manifest is written when
    the lease is first taken, so an evictor that sees the set's lease free also sees the set's
    members. Must be called inside :func:`copy_region`.
    """
    with _LEASE_MUTEX:
        fd = _LEASES.get(key)
        if fd is None:
            lease, manifest = set_files(stage, key)
            fd = _open(lease)
            fcntl.flock(fd, fcntl.LOCK_SH)
            _LEASES[key] = fd
            _write_manifest(manifest, members)
        os.utime(fd)


def release_leases() -> None:
    """Drop every set lease this process holds. Process exit does the same implicitly."""
    with _LEASE_MUTEX:
        for fd in _LEASES.values():
            os.close(fd)
        _LEASES.clear()


def leased_count() -> int:
    """Number of sets this process holds a lease on (one fd each)."""
    with _LEASE_MUTEX:
        return len(_LEASES)
