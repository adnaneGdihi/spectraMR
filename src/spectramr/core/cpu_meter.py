"""CPU time of each task of a run (training thread, loader, writers), per phase of the run.

A daemon thread reads ``/proc/self/task`` every ``interval_s`` and charges each OS thread's CPU
time to a task and to the phase the loop is in. The training thread only sets the phase, so it
never waits for a measurement. ``core.cpu_demand`` turns the record into a core count.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import defaultdict
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Any

__all__ = [
    "CpuMeter",
    "add_wait",
    "phase",
    "read_thread_cpu",
    "set_phase",
    "start",
    "stop",
    "waited",
    "waiting",
]

logger = logging.getLogger(__name__)

TASK_DIR = "/proc/self/task"
#: Thread name prefix -> task. The kernel keeps 15 characters of a native thread's name.
NAME_TASKS: tuple[tuple[str, str], ...] = (
    ("spectramr-loade", "loader"),
    ("snapshot-writer", "snapshot_writer"),
    ("ckpt-writer", "checkpoint_writer"),
    ("metrics-png", "image_writer"),
    ("tensorboard", "tensorboard"),
    ("cpu-meter", "meter"),
    ("pt_autograd", "backward"),
)
#: Timeline bins kept; when full, neighbours merge and the bin width doubles.
MAX_BINS = 32


def read_thread_cpu(task_dir: str = TASK_DIR) -> dict[int, tuple[str, float]]:
    """``{tid: (kernel name, CPU seconds)}`` of this process's live threads."""
    tick = os.sysconf("SC_CLK_TCK")
    out: dict[int, tuple[str, float]] = {}
    for tid in os.listdir(task_dir):
        try:
            with open(f"{task_dir}/{tid}/stat") as fh:
                text = fh.read()
        except OSError:  # the thread ended between the listing and the read
            continue
        # The name is parenthesised and may itself hold spaces or parentheses.
        name = text[text.index("(") + 1 : text.rindex(")")]
        fields = text[text.rindex(")") + 2 :].split()
        out[int(tid)] = (name, (int(fields[11]) + int(fields[12])) / tick)
    return out


def _python_names() -> dict[int, str]:
    """Python threads by native id; TensorBoard's thread is known only by its class."""
    names = {}
    for t in threading.enumerate():
        if t.native_id is not None:
            tensorboard = type(t).__name__ == "_EventLoggerThread"
            names[t.native_id] = "tensorboard" if tensorboard else t.name
    return names


class CpuMeter:
    """Charges thread CPU time to (phase, task) until :meth:`close`."""

    def __init__(self, *, interval_s: float = 2.0) -> None:
        """Construct on the training thread: the calling thread is charged as ``main``."""
        if interval_s <= 0:
            raise ValueError(f"interval_s must be > 0, got {interval_s}")
        self._main = threading.get_native_id()
        self._interval = interval_s
        self._phase = "startup"
        self._switched: str | None = None
        self._cpu: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self._wall: dict[str, float] = defaultdict(float)
        self._waits: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self._bins: list[dict[str, float]] = [{}]
        self._bin_s = interval_s
        self._last = read_thread_cpu()
        self._last_process = time.process_time()
        self._t0 = self._t = time.monotonic()
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._done = False
        self._thread = threading.Thread(target=self._loop, name="cpu-meter", daemon=True)
        self._thread.start()

    def set_phase(self, name: str) -> str:
        """Enter ``name``; returns the phase left. Only wakes the sampler, never waits for it."""
        previous, self._phase = self._phase, name
        if name != previous:
            self._switched = previous
            self._wake.set()
        return previous

    def add_wait(self, task: str, seconds: float) -> None:
        self._waits[self._phase][task] += seconds

    def _loop(self) -> None:
        while not self._done:
            self._wake.wait(self._interval)
            self._wake.clear()
            left, self._switched = self._switched, None
            self.sample(left or self._phase)

    def _task(self, tid: int, name: str, python: dict[int, str]) -> str:
        if tid == self._main:
            return "main"
        name = python.get(tid, name)
        return next((task for prefix, task in NAME_TASKS if name.startswith(prefix)), "pools")

    def sample(self, phase: str) -> None:
        """Charge the CPU time since the last sample to ``phase``."""
        with self._lock:
            now, process, threads = time.monotonic(), time.process_time(), read_thread_cpu()
            python = _python_names()
            used: dict[str, float] = defaultdict(float)
            for tid, (name, cpu) in threads.items():
                before = self._last.get(tid)
                # A reused tid restarts from zero: its whole time is new.
                base = before[1] if before is not None and before[1] <= cpu else 0.0
                if cpu > base:
                    used[self._task(tid, name, python)] += cpu - base
            # Threads that ended since the last sample are visible only in the process total.
            ended = (process - self._last_process) - sum(used.values())
            if ended > 0.05:
                used["ended_threads"] += ended
            for task, seconds in used.items():
                self._cpu[phase][task] += seconds
            self._wall[phase] += now - self._t
            self._timeline(now, used)
            self._last, self._last_process, self._t = threads, process, now

    def _timeline(self, now: float, used: dict[str, float]) -> None:
        index = int((now - self._t0) / self._bin_s)
        while index >= MAX_BINS:
            pairs = [self._bins[i : i + 2] for i in range(0, len(self._bins), 2)]
            self._bins = [
                {t: sum(b.get(t, 0.0) for b in pair) for t in set().union(*pair)} for pair in pairs
            ]
            self._bin_s *= 2
            index = int((now - self._t0) / self._bin_s)
        while len(self._bins) <= index:
            self._bins.append({})
        for task, seconds in used.items():
            self._bins[index][task] = self._bins[index].get(task, 0.0) + seconds

    def record(self) -> dict[str, Any]:
        """Wall and mean cores per task in each phase, the main thread's waits, and the timeline."""
        with self._lock:
            phases = {
                name: {
                    "wall_s": round(wall, 2),
                    "main_waited_s": {t: round(s, 2) for t, s in sorted(self._waits[name].items())},
                    "cores": {
                        t: round(s / wall, 3) for t, s in sorted(self._cpu[name].items()) if wall
                    },
                }
                for name, wall in self._wall.items()
            }
            bins = [
                {t: round(s / self._bin_s, 3) for t, s in sorted(b.items())} for b in self._bins
            ]
            return {
                "phases": phases,
                "timeline": {"bin_s": self._bin_s, "cores": bins},
            }

    def close(self) -> dict[str, Any]:
        """Take the last sample, stop the thread and return :meth:`record`."""
        if not self._done:
            self._done = True
            self._wake.set()
            self._thread.join()
        return self.record()


_active: CpuMeter | None = None


def start(*, interval_s: float = 2.0) -> CpuMeter | None:
    """Start the process's meter on the calling (training) thread; None where /proc is absent."""
    global _active
    stop()
    if not os.path.isdir(TASK_DIR):
        logger.info("[CPU] no %s on this platform; the run records no CPU profile", TASK_DIR)
        return None
    _active = CpuMeter(interval_s=interval_s)
    return _active


def stop() -> dict[str, Any] | None:
    """Stop the active meter and return its record; None when none is running."""
    global _active
    meter, _active = _active, None
    return None if meter is None else meter.close()


def set_phase(name: str) -> None:
    """Enter ``name`` until the next phase; a no-op without an active meter."""
    if _active is not None:
        _active.set_phase(name)


def add_wait(task: str, seconds: float) -> None:
    """Record a wait the training thread already timed; a no-op without an active meter."""
    if _active is not None:
        _active.add_wait(task, seconds)


@contextmanager
def phase(name: str) -> Iterator[None]:
    """Charge everything inside to ``name``; a no-op without an active meter."""
    meter = _active
    if meter is None:
        yield
        return
    previous = meter.set_phase(name)
    try:
        yield
    finally:
        meter.set_phase(previous)


@contextmanager
def waiting(task: str) -> Iterator[None]:
    """Count the time the training thread is held up by background ``task``, per phase."""
    meter = _active
    if meter is None or threading.get_native_id() != meter._main:
        yield
        return
    started = time.monotonic()
    try:
        yield
    finally:
        meter.add_wait(task, time.monotonic() - started)


def waited(items: Iterable[Any], task: str) -> Iterator[Any]:
    """``items``, counting the time each one takes to arrive as :func:`waiting`."""
    iterator = iter(items)
    while True:
        with waiting(task):
            try:
                item = next(iterator)
            except StopIteration:
                return
        yield item
