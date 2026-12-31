"""The scans of one session, simulated side by side where that is faster.

A play by tissue (``play_sum: tissues``) spends most of its time in the library's phase graph, on the
host and without the GIL. A play cell by cell fills the GPU and its memory, so those run in turn. The
scans are the same bits either way: each has its own seeds. All data is SIMULATED.
"""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import cache, lru_cache
from typing import Any

import torch

from spectramr.core.device_backend import backend_for

__all__ = ["acquire_all", "load_linalg", "use_device"]

_LOADING = threading.Lock()


@lru_cache(maxsize=1)
def _pool(pid: int) -> ThreadPoolExecutor:
    """One per process: a forked loader worker does not get its parent's threads."""
    return ThreadPoolExecutor(min(8, len(os.sched_getaffinity(0))), "scanner-twin-play")


@cache
def _load_linalg(pid: int, device: torch.device) -> None:
    torch.linalg.inv(torch.eye(1, device=device))


def load_linalg(device: torch.device) -> None:
    """torch loads its linear algebra at the first call, and not safely from several threads."""
    with _LOADING:  # ``cache`` alone lets two loader threads in
        _load_linalg(os.getpid(), device)


def use_device(device: torch.device) -> None:
    """Make ``device`` the current one: that belongs to a thread, and a loader has its own."""
    if device.index is not None:
        backend_for(device).set_device(device.index)


def acquire_all(
    scanner: Any, anatomy: str, maps: Any, condition: Any, plays: list[tuple[str, int, list[int]]]
) -> list[Any]:
    """``scanner.acquire`` of every ``(protocol, noise seed, lines)`` of ``plays``, in their order, which is
    that of the session."""

    def scan(play: tuple[int, tuple[str, int, list[int]]]) -> Any:
        index, (name, seed, lines) = play
        now = condition
        if now.session is not None:
            now = now._replace(session=now.session._replace(scan=index))
        return scanner.acquire(anatomy, name, maps, now, lines, seed)

    if scanner.config.play_sum != "tissues":
        return [scan(play) for play in enumerate(plays)]
    device = maps.pd.device

    def beside(play: tuple[int, tuple[str, int, list[int]]]) -> Any:
        use_device(device)
        return scan(play)

    load_linalg(device)
    return list(_pool(os.getpid()).map(beside, enumerate(plays)))
