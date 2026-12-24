"""Snapshot writes on one background thread, so a snapshot step does not wait on the encoders.

The training thread only queues the capture: device tensors are copied to pinned host memory
without a wait, and per-stage work such as the loader's change test is deferred. The session
resolves the deferred extras (which read the live batch) before the hand-off. Here the trace
is settled first (the copies waited on, the deferred work run), then rendered, PNG-encoded,
and written with its overview and manifest.

One thread, not a pool: :class:`TraceWriter` caches coil-map PNGs across steps, and a
single worker keeps that cache and the step order race-free. It is one of the cores the
main process holds back from the loader workers (``data.loader.reserved_cores``), and on
Linux it runs at a lower scheduling priority, so on a node without SMT the training thread
wins any contention. At most ``max_pending`` traces wait; the next submit blocks on the
oldest, which bounds the host memory the queue can hold.

A failed write is logged and counted, never raised: a snapshot is a diagnostic, and the
synchronous writer it replaces was fail-soft in the same way.
"""

from __future__ import annotations

import logging
import os
import threading
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from spectramr.core import cpu_meter
from spectramr.core.snapshot_trace import SnapshotTrace

logger = logging.getLogger(__name__)

#: Traces allowed to wait for the writer before ``submit`` blocks.
MAX_PENDING = 2
#: Linux niceness added to the writer thread; the training thread keeps the default.
WRITER_NICENESS = 10

WriteFn = Callable[[SnapshotTrace, dict[str, Any]], Path]


def _lower_priority(niceness: int) -> bool:
    """Lower the calling thread's priority; False where the platform has no per-thread nice."""
    if not hasattr(os, "setpriority") or not hasattr(threading, "get_native_id"):
        return False
    try:
        tid = threading.get_native_id()
        os.setpriority(os.PRIO_PROCESS, tid, os.getpriority(os.PRIO_PROCESS, tid) + niceness)
    except OSError:
        return False
    return True


class BackgroundTraceWriter:
    """Runs ``write(trace, head)`` on one background thread, in submission order."""

    threads = 1

    def __init__(
        self, write: WriteFn, *, max_pending: int = MAX_PENDING, niceness: int = WRITER_NICENESS
    ) -> None:
        if max_pending < 1:
            raise ValueError(f"max_pending must be >= 1, got {max_pending}")
        self._write = write
        self._max_pending = max_pending
        self._pending: deque[Future] = deque()
        self.failures = 0
        self.written = 0
        self.lowered_priority: bool | None = None
        self._pool: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=self.threads,
            thread_name_prefix="snapshot-writer",
            initializer=self._init_thread,
            initargs=(niceness,),
        )
        # The pool starts its thread lazily; start it now so the first manifest's provenance is set.
        self._pool.submit(int).result()

    def _init_thread(self, niceness: int) -> None:
        self.lowered_priority = _lower_priority(niceness)

    def submit(self, trace: SnapshotTrace, head: dict[str, Any]) -> None:
        """Queue one trace; blocks on the oldest pending write when the queue is full."""
        if self._pool is None:
            raise RuntimeError("BackgroundTraceWriter.submit after close()")
        while len(self._pending) >= self._max_pending:
            self._settle(self._pending.popleft())
        self._pending.append(self._pool.submit(self._run, trace, head))

    def _run(self, trace: SnapshotTrace, head: dict[str, Any]) -> None:
        try:
            trace.settle()
            out = self._write(trace, head)
        except Exception as exc:  # a diagnostic must not end the run, but must be seen
            self.failures += 1
            logger.warning("[snapshot] %s step %d not written: %s", trace.phase, trace.step, exc)
            return
        self.written += 1
        logger.info("[snapshot] %d stages -> %s", len(trace.stages), out)

    @staticmethod
    def _settle(future: Future) -> None:
        with cpu_meter.waiting("snapshot_writer"):
            future.result()  # _run never raises; this only waits

    def drain(self) -> None:
        """Wait for every queued write."""
        while self._pending:
            self._settle(self._pending.popleft())

    def close(self) -> None:
        """Drain, then stop the thread. Idempotent."""
        if self._pool is None:
            return
        self.drain()
        self._pool.shutdown(wait=True)
        self._pool = None

    def provenance(self) -> dict[str, Any]:
        """What the run's snapshot writes ran on, for the manifest head."""
        return {
            "mode": "background",
            "threads": self.threads,
            "max_pending": self._max_pending,
            "lowered_priority": self.lowered_priority,
        }
