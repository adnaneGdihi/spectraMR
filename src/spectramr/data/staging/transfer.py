"""Copy one source into its versioned destination, at most once across all concurrent stagers."""

from __future__ import annotations

import logging
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .layout import StagingError, file_key
from .locks import copy_lock

logger = logging.getLogger(__name__)


def complete(dest: Path, size: int) -> bool:
    """Whether ``dest`` exists with the source's size. A version name alone is not proof."""
    try:
        return dest.stat().st_size == size
    except FileNotFoundError:
        return False


def _remove_partials(dest: Path) -> None:
    """Partials of ``dest``. Called under its copy lock, so every one is from a dead copier."""
    for stale in dest.parent.glob(f"{dest.name}.partial.*"):
        stale.unlink(missing_ok=True)


def _fsync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def ensure_copy(
    stage: Path,
    source: Path,
    dest: Path,
    st: os.stat_result,
    copy: Callable[[Path, Path], Any] | None = None,
    stopped: Callable[[], bool] | None = None,
) -> tuple[bool, int]:
    """Make ``dest`` a complete copy of ``source``; return ``(copied_here, bytes_written)``.

    ``st`` is the source's stat that named ``dest``. A source that no longer has it after the
    copy raises, and nothing is left under a name that a later run would reuse.

    The fast path is an existence check plus a size check. The copy is fsynced before the rename,
    so a name that exists is complete even after a crash. Otherwise the per-file lock serialises
    copiers, and the loser of the race re-checks under the lock and reports the file as reused.
    """
    size = st.st_size
    if complete(dest, size):
        return False, 0
    with copy_lock(stage, dest, stopped):
        if complete(dest, size):
            return False, 0
        if dest.exists():
            logger.warning("[STAGING] %s has the wrong size; copying it again", dest)
            dest.unlink()
        _remove_partials(dest)
        partial = dest.with_name(f"{dest.name}.partial.{os.getpid()}")
        try:
            # Looked up at call time so a test can wrap the copy.
            (copy or shutil.copyfile)(source, partial)
            _fsync(partial)
            if file_key(source.stat()) != file_key(st):
                raise StagingError(f"{source} changed while it was copied")
            os.utime(partial, ns=(st.st_mtime_ns, st.st_mtime_ns))
            os.replace(partial, dest)
            _fsync(dest.parent)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
    return True, size


def discard(stage: Path, dest: Path, stopped: Callable[[], bool] | None = None) -> None:
    """Delete the copy ``dest``: its source turned out to have changed."""
    with copy_lock(stage, dest, stopped):
        dest.unlink(missing_ok=True)
