"""Where staged copies live: the per-user root, the private directory and the versioned names.

A copy's path is ``<root>/<user>/spectramr_stage/<abs parent>/@<key>/<name>``. The key is the
source's ``<mtime_ns>-<size>`` (or a digest of a file set), so a changed source gets a new
directory and never overwrites a copy another job has open. The basename is kept, because
readers dispatch on suffix and on file name. Locks, leases and set manifests live apart in
``<stage>/.locks``, so a version directory lists only data.
"""

from __future__ import annotations

import hashlib
import logging
import os
import pwd
import stat
from collections.abc import Iterable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

STAGE_DIR = "spectramr_stage"
VERSION_PREFIX = "@"
EVICT_LOCK = ".evict.lock"
GATE_LOCK = ".gate.lock"
LOCK_DIR = ".locks"


class StagingError(RuntimeError):
    """The node-local stage cannot be used safely (not private, not ours, bad root)."""


class StagingNoSpaceError(RuntimeError):
    """The files do not fit on the node-local root with ``min_free_gb`` to spare."""


def user_name() -> str:
    """The account name that owns the stage directory: from the uid, never the environment."""
    uid = os.getuid()
    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        logger.warning("data.staging: uid %d has no passwd entry; using 'uid-%d'", uid, uid)
        return f"uid-{uid}"


def _private_dir(path: Path) -> None:
    path.mkdir(mode=0o700, exist_ok=True)
    st = path.stat()
    if st.st_uid != os.getuid():
        raise StagingError(f"data.staging: {path} is owned by uid {st.st_uid}, not this user")
    if stat.S_IMODE(st.st_mode) != 0o700:
        os.chmod(path, 0o700)


def stage_dir(cfg: Any) -> Path:
    """Create (if needed) and return ``<root>/<user>/spectramr_stage``, mode 0700."""
    root = Path(cfg.root)
    if not root.is_absolute():
        raise StagingError(f"data.staging.root must be an absolute path, got {cfg.root!r}")
    user_root = root / user_name()
    root.mkdir(parents=True, exist_ok=True)  # the root itself (e.g. /tmp) is not ours to chmod
    _private_dir(user_root)
    stage = user_root / STAGE_DIR
    _private_dir(stage)
    _private_dir(stage / LOCK_DIR)
    return stage


def set_key(entries: list[tuple[str, os.stat_result]]) -> str:
    """Version key for a set of files staged together: a digest of their names and file keys."""
    rows = sorted(entries, key=lambda e: e[0])
    text = "\n".join(f"{n}\t{file_key(st)}" for n, st in rows)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def file_key(st: os.stat_result) -> str:
    """A file's version. ``ctime`` too: ``cp -p``, ``rsync -a`` and ``tar`` restore the mtime."""
    return f"{st.st_mtime_ns}-{st.st_size}-{st.st_ctime_ns}"


def dest_path(stage: Path, source: Path, key: str) -> Path:
    """The versioned copy of ``source`` under ``stage``: its directory mirrored, then ``@key/name``."""
    resolved = source.resolve()
    rel_parent = Path(str(resolved.parent).lstrip(os.sep))
    return stage / rel_parent / f"{VERSION_PREFIX}{key}" / resolved.name


def tree_path(root: Path, members: list[tuple[str, os.stat_result]]) -> Path:
    """Where the files ``members`` of ``root`` lie under a stage, side by side as they do there:
    ``<root>/@<digest of their names and versions>``."""
    return Path(str(root.resolve()).lstrip(os.sep), f"{VERSION_PREFIX}{set_key(members)}")


def source_of(stage: Path, path: str | Path) -> Path:
    """The source a copy under ``stage`` was made from; ``path`` itself when it is not a copy.

    Inverts :func:`dest_path` and the ``stage_tree`` layout: the mirrored source directory, then
    the right-most ``@<key>`` component, then the name (or the tree-relative path).
    """
    path = Path(path)
    try:
        parts = path.relative_to(stage).parts
    except ValueError:
        return path
    for i in range(len(parts) - 2, -1, -1):
        if parts[i].startswith(VERSION_PREFIX):
            return Path(os.sep, *parts[:i], *parts[i + 1 :])
    return path


def copy_lock_path(stage: Path, dest: Path) -> Path:
    """The exclusive lock held while ``dest`` is copied, kept under ``stage/.locks``."""
    key = hashlib.sha256(str(dest).encode()).hexdigest()[:32]
    return stage / LOCK_DIR / f"{key}.lock"


def set_key_of(dests: Iterable[Path]) -> str:
    """Identity of one staging call's set: a digest of its versioned destination paths."""
    text = "\n".join(sorted(str(d) for d in dests))
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def set_files(stage: Path, key: str) -> tuple[Path, Path]:
    """``(lease, manifest)`` of a set. The manifest lists the set's member destinations."""
    return stage / LOCK_DIR / f"set-{key}.lease", stage / LOCK_DIR / f"set-{key}.manifest"
