"""Files read, hashed and written on threads while the steps compute."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from functools import cache
from pathlib import Path
from threading import BoundedSemaphore
from typing import Any

from spectramr.core.resources import cpu_resources
from spectramr.data.analysis.kinds import Kind
from spectramr.infrastructure.checkpointing.migration.commit import sha256_of

__all__ = ["Hashes", "Writes", "each", "workers"]

_WRITERS = 4
_PENDING_SERIES = 2


@cache
def workers() -> int:
    """The CPUs this process may use, not those of the node."""
    return max(1, int(cpu_resources()["usable_cores"] or 1))


def each[T](run: Callable[[Any], T], items: Iterable[Any]) -> list[T]:
    """``run`` on every item, several at a time, in their order; the first error is raised."""
    items = list(items)
    count = min(workers(), len(items))
    if count < 2:
        return [run(item) for item in items]
    with ThreadPoolExecutor(count) as pool:
        return list(pool.map(run, items))


class Hashes:
    """SHA-256 of files, started at once; :meth:`fill` puts each into its record."""

    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(workers())
        self._started: list[tuple[dict[str, Any], Future[str]]] = []

    def record(self, path: Path) -> dict[str, Any]:
        """The record of ``path``, its ``sha256`` None until :meth:`fill`."""
        out: dict[str, Any] = {"path": str(path), "sha256": None}
        self._started.append((out, self._pool.submit(sha256_of, path)))
        return out

    def fill(self) -> None:
        self._pool.shutdown(wait=True)
        for record, future in self._started:
            record["sha256"] = future.result()


class Writes:
    """Outputs written on threads from host memory, at most two series waiting at a time.

    Leaving the block waits for every file; the first error is raised at the next :meth:`put` or
    there, and ``failed`` names its step."""

    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(min(workers(), _WRITERS))
        self._room = BoundedSemaphore(_PENDING_SERIES)
        self._started: list[tuple[str, Future[None]]] = []
        self.failed: str | None = None

    def __enter__(self) -> Writes:
        return self

    def __exit__(self, kind: Any, value: Any, trace: Any) -> None:
        self._pool.shutdown(wait=True)
        if kind is None:
            self._raise_first()

    def put(self, step: str, kind: Kind, path: Path, value: Any) -> None:
        self._raise_first()
        series = kind.image is not None and value.data.ndim > 3
        if series:
            self._room.acquire()
        try:
            if kind.image is not None:
                value = kind.image.to_host(value)
            future = self._pool.submit(kind.write, path, value)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
        except BaseException:
            if series:
                self._room.release()
            raise
        if series:
            future.add_done_callback(lambda _: self._room.release())
        self._started.append((step, future))

    def _raise_first(self) -> None:
        for step, future in self._started:
            if future.done() and (error := future.exception()) is not None:
                self.failed = step
                raise error
        self._started = [(step, future) for step, future in self._started if not future.done()]
