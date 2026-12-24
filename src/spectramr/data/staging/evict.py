"""LRU eviction of this user's staged sets. Callers hold :func:`locks.exclusive`.

An entry is one staging call's set, described by its manifest. Its last use is its lease mtime
(touched on every call). A set is removable only if its lease can be taken LOCK_EX|LOCK_NB,
which fails while any job holds it. Its member files are deleted only when no other manifest
still references them, so a file shared by two sets survives until the last of them goes.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Iterable
from pathlib import Path

from .layout import LOCK_DIR, VERSION_PREFIX, copy_lock_path, set_files
from .locks import try_lock

logger = logging.getLogger(__name__)

_MANIFEST_PREFIX, _MANIFEST_SUFFIX = "set-", ".manifest"


def _keys(stage: Path) -> list[str]:
    names = (stage / LOCK_DIR).glob(f"{_MANIFEST_PREFIX}*{_MANIFEST_SUFFIX}")
    return [p.name[len(_MANIFEST_PREFIX) : -len(_MANIFEST_SUFFIX)] for p in names]


def _members(stage: Path, key: str) -> list[Path]:
    manifest = set_files(stage, key)[1]
    if not manifest.exists():
        return []
    return [Path(line) for line in manifest.read_text().splitlines() if line]


def _last_used(stage: Path, key: str) -> float:
    lease, manifest = set_files(stage, key)
    return (lease if lease.exists() else manifest).stat().st_mtime


def _referenced_by_others(stage: Path, key: str) -> set[str]:
    refs: set[str] = set()
    for other in _keys(stage):
        if other != key:
            refs.update(str(m) for m in _members(stage, other))
    return refs


def _prune_dirs(stage: Path, start: Path) -> None:
    """Remove now-empty directories from ``start`` up to, not including, ``stage``."""
    current = start
    while current != stage and stage in current.parents:
        try:
            current.rmdir()
        except OSError:
            return
        current = current.parent


def _entries_with_partials(stage: Path) -> list[Path]:
    """Version directories under ``stage`` (leaves that hold data and partials)."""
    found: list[Path] = []
    for dirpath, dirnames, _files in os.walk(stage):
        keep = []
        for name in dirnames:
            if name.startswith(VERSION_PREFIX):
                found.append(Path(dirpath) / name)
            else:
                keep.append(name)
        dirnames[:] = keep
    return found


def evict_lru(
    stage: Path, deficit: float, min_age_s: float, protected: Iterable[Path]
) -> tuple[int, int]:
    """Remove least-recently-used removable sets until ``deficit`` bytes are freed.

    A set is skipped if its lease is held, if it was used within ``min_age_s``, or if it
    contains a file in ``protected`` (the files the current call is about to read). Returns
    ``(sets_removed, bytes_freed)``; only bytes actually deleted count.
    """
    keep = {str(p) for p in protected}
    now = time.time()
    keys = sorted(_keys(stage), key=lambda k: _last_used(stage, k))
    removed = freed = 0
    for key in keys:
        if freed >= deficit:
            break
        if now - _last_used(stage, key) < min_age_s:
            break  # sorted by last use: every later set is newer still
        members = _members(stage, key)
        if any(str(m) in keep for m in members):
            continue
        lease = set_files(stage, key)[0]
        fd = try_lock(lease)
        if fd is None:
            continue
        try:
            size = _remove_set(stage, key, members)
        finally:
            os.close(fd)
        removed += 1
        freed += size
        logger.info("[STAGING] evicted set %s (%.2f GB)", key, size / 1e9)
    return removed, freed


def _remove_set(stage: Path, key: str, members: list[Path]) -> int:
    """Delete the set's unshared member files, then its manifest and lease. Caller holds the lease."""
    shared = _referenced_by_others(stage, key)
    size = 0
    for member in members:
        if str(member) in shared:
            continue
        if member.exists():
            size += member.stat().st_size
            member.unlink()
        copy_lock_path(stage, member).unlink(missing_ok=True)
        _prune_dirs(stage, member.parent)
    set_files(stage, key)[1].unlink(missing_ok=True)
    set_files(stage, key)[0].unlink(missing_ok=True)
    return size


def remove_stale_partials(stage: Path) -> int:
    """Remove ``*.partial.*`` whose file's copy lock is free, i.e. left by a killed copier."""
    removed = 0
    for entry in _entries_with_partials(stage):
        for partial in entry.glob("*.partial.*"):
            dest = entry / partial.name.split(".partial.")[0]
            fd = try_lock(copy_lock_path(stage, dest))
            if fd is None:
                continue
            try:
                partial.unlink(missing_ok=True)
                removed += 1
            finally:
                os.close(fd)
    return removed
