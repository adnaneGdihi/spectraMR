"""How much may still be written under a stage, counting what this process has already promised.

Three limits hold on a RAM-backed stage (``/tmp`` on many nodes) and one on a disk: the
filesystem's free space, the memory left to the job, and the memory left on the node.
"""

from __future__ import annotations

import functools
import shutil
import threading
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from spectramr.core.memory_headroom import (
    is_memory_backed,
    job_memory_headroom,
    node_memory_available,
)

from .layout import StagingNoSpaceError
from .locks import StopRequested

_CHANGED = threading.Condition()
_QUEUED: Counter[Path] = Counter()  # bytes of queued files not copied yet
_WRITING: Counter[Path] = Counter()  # bytes of the files being copied now

on_ram = functools.lru_cache(maxsize=None)(is_memory_backed)


def job_left(stage: Path) -> int | None:
    """What this job may still put in memory; ``None`` off a RAM disk or without a limit."""
    return job_memory_headroom() if on_ram(stage) else None


def shared_free(stage: Path) -> int:
    """What the filesystem, and on a RAM disk the node, has left; evicting a copy adds to it."""
    free = shutil.disk_usage(stage).free
    node = node_memory_available() if on_ram(stage) else None
    return free if node is None else min(free, node)


def free_bytes(stage: Path) -> int:
    job = job_left(stage)
    return shared_free(stage) if job is None else min(shared_free(stage), job)


def queued(stage: Path) -> int:
    with _CHANGED:
        return _QUEUED[stage]


def queue(stage: Path, size: int) -> None:
    """Promise ``size`` more bytes to queued copies; negative once they are copied or dropped."""
    with _CHANGED:
        _QUEUED[stage] += size


@contextmanager
def claim(stage: Path, size: int, floor: float, stopped: Callable[[], bool]) -> Iterator[None]:
    """Hold ``size`` bytes for one copy, or raise when ``floor`` bytes would not stay free.

    Copies in progress count in full, so two copiers cannot both take the last bytes: the second
    waits for the first, then looks again.
    """
    with _CHANGED:
        while free_bytes(stage) - _WRITING[stage] - size < floor:
            if not _WRITING[stage]:
                raise StagingNoSpaceError(
                    f"a {size / 1e9:.2f} GB copy would leave less than {floor / 1e9:g} GB free"
                )
            if stopped():
                raise StopRequested
            _CHANGED.wait(0.1)
        _WRITING[stage] += size
    try:
        yield
    finally:
        with _CHANGED:
            _WRITING[stage] -= size
            _CHANGED.notify_all()
