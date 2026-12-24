"""The memory a process may still use, and whether a file written under a directory costs memory.

The one reader of the cgroup memory limit. A scheduler sets it on an ancestor of the process's own
cgroup, and a container shows its own at the root, so every level counts. A tmpfs file (``/tmp`` on
many compute nodes) is memory charged to the job that wrote it.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

__all__ = [
    "cgroup_memory_limit_gb",
    "is_memory_backed",
    "job_memory_headroom",
    "node_memory_available",
]

_MEMORY_FS = frozenset({"tmpfs", "ramfs"})
_CGROUP = Path("/sys/fs/cgroup")
#: ``(limit, usage, page cache)`` names of cgroup v2 and v1. v1's usage includes child groups and
#: its plain ``*_file`` rows do not; the ``total_`` rows do.
_FILES = {
    "": ("memory.max", "memory.current", ("inactive_file", "active_file")),
    "memory": (
        "memory.limit_in_bytes",
        "memory.usage_in_bytes",
        ("total_inactive_file", "total_active_file"),
    ),
}
#: cgroup v1 writes "no limit" as a number near 2**63.
_UNLIMITED = 1 << 50


def is_memory_backed(path: Path, mountinfo: str | None = None) -> bool:
    """Whether ``path``, which must exist, lies on a tmpfs or a ramfs."""
    dev = os.stat(path).st_dev
    want = f"{os.major(dev)}:{os.minor(dev)}"
    text = Path("/proc/self/mountinfo").read_text() if mountinfo is None else mountinfo
    for line in text.splitlines():
        mount, _, filesystem = line.partition(" - ")
        if mount.split()[2] == want:
            return filesystem.split()[0] in _MEMORY_FS
    return False


def _number(path: Path) -> int | None:
    try:
        return int(path.read_text())
    except (OSError, ValueError):  # absent, or "max"
        return None


def _rows(path: Path) -> dict[str, int]:
    try:
        lines = [line.split() for line in path.read_text().splitlines()]
        return {row[0].rstrip(":"): int(row[1]) for row in lines if len(row) > 1}
    except (OSError, ValueError):
        return {}


def _limits(root: Path, membership: str | None) -> Iterator[tuple[int, Path, str]]:
    """``(limit, group directory, controller)`` of every limited level above this process."""
    if membership is None:
        try:
            membership = Path("/proc/self/cgroup").read_text()
        except OSError:
            return
    for line in membership.splitlines():
        _, controllers, group = line.split(":", 2)
        kind = "memory" if "memory" in controllers.split(",") else controllers
        if kind not in _FILES:
            continue
        base = root / kind if kind else root
        here = base / group.lstrip("/")
        for level in (here, *here.parents):
            limit = _number(level / _FILES[kind][0])
            if limit is not None and 0 < limit < _UNLIMITED:
                yield limit, level, kind
            if level == base:
                break


def cgroup_memory_limit_gb(root: Path = _CGROUP, membership: str | None = None) -> float | None:
    """The tightest memory limit on this process in GB (2**30), or ``None`` without one.

    ``psutil.virtual_memory()`` reports the host's memory inside a container or a job.
    """
    found = [limit for limit, _, _ in _limits(root, membership)]
    return round(min(found) / 1024**3, 2) if found else None


def job_memory_headroom(root: Path = _CGROUP, membership: str | None = None) -> int | None:
    """Bytes this process may still charge before a cgroup limit, or ``None`` without a limit.

    Page cache counts as free: the kernel drops it before it reports the group out of memory.
    """
    left: list[int] = []
    for limit, level, kind in _limits(root, membership):
        _, usage_name, cache = _FILES[kind]
        usage = _number(level / usage_name)
        if usage is not None:
            stat = _rows(level / "memory.stat")
            left.append(limit - usage + sum(stat.get(name, 0) for name in cache))
    return min(left) if left else None


def node_memory_available(meminfo: Path = Path("/proc/meminfo")) -> int | None:
    """Bytes the node can still hand out (``MemAvailable``), whichever job used the rest."""
    kib = _rows(meminfo).get("MemAvailable")
    return None if kib is None else kib * 1024
