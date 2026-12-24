"""The copy threads of one run (``data.staging.when: during``) and what they did.

``background`` queues the files and hands over each pass; this module copies them.
"""

from __future__ import annotations

import errno
import logging
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spectramr.core import native_extension

from . import room
from .layout import StagingError, StagingNoSpaceError, file_key
from .locks import StopRequested, copy_region
from .transfer import complete, discard, ensure_copy

logger = logging.getLogger(__name__)

_GB = 1e9
#: The loader reads the same filesystem, so ``data.staging.threads`` is capped at this many.
COPY_THREADS = 2
_PIECE = 16 << 20
#: How long the end of a run waits for a copy that hangs, on a dead file server for instance.
CLOSE_WAIT_S = 10.0
_CALLS = ("clear", "first_use", "identity", "register", "stats")
_BINDINGS = ("DatasetIndex", *(f"staged_{name}" for name in _CALLS))


@dataclass(frozen=True)
class Job:
    stage: Path
    dest: Path
    key: str
    size: int
    owed: int  #: bytes this copy will add to the stage; 0 for a copy an earlier run left
    min_free: float


def _native() -> Any:
    return native_extension.extension_for(
        "data.staging.when: during needs spectramr_io's staged copies", _BINDINGS
    )


def unavailable() -> str | None:
    """Why ``during`` cannot run with the installed extension, or ``None``."""
    try:
        _native()
    except ImportError as err:
        return str(err)
    return None


def pass_files(native: Any, dataset: Any, order: list[int]) -> list[str] | None:
    """The files items ``order`` of ``dataset`` read, by first use; ``None`` if it cannot be told.

    A wrapper says which dataset it serves, and which of its items, through ``served_items``.
    """
    while not isinstance(getattr(dataset, "_core", None), native.DatasetIndex):
        served = getattr(type(dataset), "served_items", None)
        if served is None:
            return None
        dataset, order = served(dataset, order)
    return native.staged_first_use(dataset._core, order)


class BackgroundStager:
    """The copy threads of one run and what they did."""

    def __init__(self, threads: int) -> None:
        self._native = _native()
        self._want = min(threads, COPY_THREADS)
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._pending: OrderedDict[str, Job] = OrderedDict()
        self._threads: list[threading.Thread] = []
        self._known: set[str] = set()
        self._unordered: set[str] = set()
        self._no_room_at: int | None = None
        self._readers = dict(self._native.staged_stats())
        self._active = 0
        self._files = self._copied = self._reused = self._bytes = self._failed = 0
        self._first_error: str | None = None
        self._started: float | None = None
        self._seconds: float | None = None

    def knows(self, source: str) -> bool:
        return source in self._known

    def add(self, jobs: dict[str, Job]) -> None:
        for job in jobs.values():
            room.queue(job.stage, job.owed)
        with self._lock:
            self._known.update(jobs)
            self._pending.update(jobs)
            self._files += len(jobs)
            self._seconds = None if jobs else self._seconds

    def start_pass(self, dataset: Any, batches: Sequence[Sequence[int]]) -> None:
        """Put the files of this pass first, by first use, and make sure the threads run."""
        if os.getpid() != self._pid or self._stop.is_set() or not self._pending:
            return
        if getattr(dataset, "_plane_pops_patches", False):
            return  # the queue's own subject loader gives the order the files are read in
        first = pass_files(self._native, dataset, [i for b in batches for i in b])
        name = type(dataset).__name__
        if first is None and name not in self._unordered:
            self._unordered.add(name)
            logger.info("[STAGING] %s gives no file order; copying in the order queued", name)
        with self._lock:
            for path in reversed(first or []):
                key = str(Path(path))
                if key in self._pending:
                    self._pending.move_to_end(key, last=False)
            if self._started is None:
                self._started = time.perf_counter()
            self._threads = [t for t in self._threads if t.is_alive()]
            for _ in range(self._want - len(self._threads)):
                thread = threading.Thread(target=self._work, name="staging-copy", daemon=True)
                self._threads.append(thread)
                thread.start()

    def _work(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                if not self._pending:
                    return
                source, job = self._pending.popitem(last=False)
                self._active += 1
            did, size, error = False, 0, None
            try:
                did, size = self._copy(source, job)
            except StopRequested:
                with self._lock:
                    self._active -= 1
                    self._pending[source] = job
                return
            except Exception as err:  # counted and reported: the source is still readable
                error = f"{source}: {type(err).__name__}: {err}"
                if getattr(err, "errno", None) in (errno.ENOSPC, errno.EDQUOT):
                    self._no_room_at = min(job.size, self._no_room_at or job.size)
            room.queue(job.stage, -job.owed)
            self._note(did, size, error)

    def _note(self, did: bool, size: int, error: str | None) -> None:
        with self._lock:
            self._active -= 1
            if error is not None:
                self._failed += 1
                self._first_error = self._first_error or error
            elif did:
                self._copied, self._bytes = self._copied + 1, self._bytes + size
            else:
                self._reused += 1
            if self._pending or self._active or self._stop.is_set():
                return
            self._seconds = time.perf_counter() - (self._started or 0.0)
        self._report()

    def _report(self) -> None:
        s = self.snapshot()
        logger.info(
            "[STAGING] while the run read: copied %d of %d file(s) (%.2f GB), reused %d, %.1fs",
            s["copied"], s["files"], s["bytes_copied"] / _GB, s["reused"], s["seconds"] or 0.0,
        )  # fmt: skip
        if s["failed"]:
            logger.warning(
                "[STAGING] %d of %d file(s) stay on the shared filesystem; first: %s",
                s["failed"], s["files"], s["first_error"],
            )  # fmt: skip

    def _copyfile(self, source: Path, dest: Path) -> None:
        with open(source, "rb") as src, open(dest, "wb") as out:
            while os.sendfile(out.fileno(), src.fileno(), None, _PIECE):
                if self._stop.is_set():
                    raise StopRequested

    def _copy(self, source: str, job: Job) -> tuple[bool, int]:
        path, stopped = Path(source), self._stop.is_set
        identity = self._native.staged_identity(source)  # before the copy: `register` compares
        st = path.stat()
        if file_key(st) != job.key:
            raise StagingError("the file changed after the data build")
        out = False, 0
        if not complete(job.dest, job.size):
            if self._no_room_at is not None and job.size >= self._no_room_at:
                raise StagingNoSpaceError("the filesystem refused a file no larger than this one")
            with (
                room.claim(job.stage, job.size, job.min_free, stopped),
                copy_region(job.stage, stopped),
            ):
                job.dest.parent.mkdir(parents=True, exist_ok=True)
                out = ensure_copy(job.stage, path, job.dest, st, self._copyfile, stopped)
        if stopped():
            raise StopRequested
        try:
            self._native.staged_register(source, str(job.dest), identity)
        except ValueError:
            if out[0]:  # one that was reused may be in use by another job
                discard(job.stage, job.dest, stopped)
            raise
        return out

    def snapshot(self) -> dict[str, Any]:
        """The provenance record; ``seconds`` is ``None`` until the last file is done."""
        now = dict(self._native.staged_stats())  # counted since the process started
        readers = {k: n if k == "entries" else n - self._readers.get(k, 0) for k, n in now.items()}
        with self._lock:
            return {
                "files": self._files,
                "copied": self._copied,
                "reused": self._reused,
                "bytes_copied": self._bytes,
                "failed": self._failed,
                "first_error": self._first_error,
                "pending": len(self._pending) + self._active,
                "threads": self._want,
                "seconds": None if self._seconds is None else round(self._seconds, 2),
                "readers": readers,
            }

    def close(self) -> dict[str, Any]:
        """Stop the copies, waiting at most ``CLOSE_WAIT_S``, and read every file from its source."""
        self._stop.set()
        deadline = time.monotonic() + CLOSE_WAIT_S
        for thread in self._threads:
            thread.join(max(0.0, deadline - time.monotonic()))
        if any(t.is_alive() for t in self._threads):
            logger.warning("[STAGING] a copy did not stop within %g s; leaving it", CLOSE_WAIT_S)
        record = self.snapshot()
        if record["seconds"] is None and self._started is not None:
            logger.info("[STAGING] the run ended with %d file(s) not copied", record["pending"])
        with self._lock:
            for job in self._pending.values():
                room.queue(job.stage, -job.owed)
            self._pending.clear()
        self._native.staged_clear()
        return record
