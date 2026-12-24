"""On-disk cache of per-group NEX-registration shifts, used when no shift store is declared.

Without a store (``data.nex_shift_root``) every DataLoader worker estimates each group's
shifts on its first draw, which costs 27-57 ms per group on the central slices. The
estimate is a pure function of the group's repetition files and the registration
window, so one file per group, keyed by a digest of those, lets the next dataset or
worker read it back bit for bit. Each file is published through :func:`atomic_publish`,
so concurrent writers never expose a partial file, and each group has its own file, so
no load-modify-write (and no lock) is needed.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from spectramr.data.m4raw_registration import SHIFT_ESTIMATOR_VERSION
from spectramr.shared.utils.safe_io import atomic_publish

__all__ = ["NexShiftCacheError", "read_cached_shifts", "shift_cache_key", "write_cached_shifts"]

_SUBDIR = "m4raw_nex_shifts"
_FORMAT = 1


class NexShiftCacheError(ValueError):
    """A cache file does not hold the group it is named for, or holds the wrong number of shifts."""


def shift_cache_key(
    rep_paths: Sequence[str | Path],
    window: range,
    *,
    registration_slices: int,
    upsample: int,
) -> str:
    """Digest of a group's file identities (path, size, mtime), its estimation parameters
    and the estimator version, so an edited estimator never reads an older one's shifts."""
    files = []
    for path in rep_paths:
        stat = Path(path).stat()
        files.append([str(Path(path).resolve()), stat.st_size, stat.st_mtime_ns])
    identity = {
        "format": _FORMAT,
        "estimator": SHIFT_ESTIMATOR_VERSION,
        "files": files,
        "window": [window.start, window.stop],
        "registration_slices": registration_slices,
        "upsample": upsample,
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _cache_file(root: str | Path, key: str) -> Path:
    return Path(root) / _SUBDIR / f"{key}.json"


def read_cached_shifts(root: str | Path, key: str, count: int) -> list[tuple[float, float]] | None:
    """The shifts stored under ``key``, or ``None`` when no file is there."""
    path = _cache_file(root, key)
    if not path.is_file():
        return None
    payload = json.loads(path.read_text())
    if payload.get("format") != _FORMAT or payload.get("key") != key:
        raise NexShiftCacheError(f"{path} does not hold the group its name gives ({key[:12]}).")
    shifts = [(float(dy), float(dx)) for dy, dx in payload["shifts"]]
    if len(shifts) != count:
        raise NexShiftCacheError(f"{path} holds {len(shifts)} shift(s) for a group of {count}.")
    return shifts


def write_cached_shifts(root: str | Path, key: str, shifts: Sequence[tuple[float, float]]) -> Path:
    """Publish ``shifts`` under ``key`` atomically; the file is named by the key."""
    path = _cache_file(root, key)
    payload = {"format": _FORMAT, "key": key, "shifts": [list(s) for s in shifts]}
    atomic_publish(path, lambda tmp: Path(tmp).write_text(json.dumps(payload)))
    return path
