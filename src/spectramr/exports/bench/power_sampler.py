"""Turn a cumulative energy counter into window power (SPEC-LIFECYCLE-001 Q8).

Cost class: host-side, one daemon thread polling a counter every ``INTERVAL_S`` for the window.
"""

import threading
import time
from collections.abc import Callable

from spectramr.exports.bench.power import PowerStats

INTERVAL_S = 0.05


class SensorUnavailableError(Exception):
    """A power sensor is absent or unreadable; the message is the reason stated in the report."""


class WrappingCounter:
    """Accumulate a raw counter that wraps at ``max_range`` into a monotonic total."""

    def __init__(self, max_range: float) -> None:
        self.max_range = max_range
        self.total = 0.0
        self._last: float | None = None

    def update(self, raw: float) -> float:
        if self._last is not None:
            self.total += (
                raw - self._last if raw >= self._last else raw + self.max_range - self._last
            )
        self._last = raw
        return self.total


class IntervalSampler:
    """Mean and peak watts over a window from ``read_joules()`` (cumulative, wrap-corrected)."""

    def __init__(self, read_joules: Callable[[], float], interval_s: float = INTERVAL_S) -> None:
        self._read = read_joules
        self._interval = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._peak = 0.0
        self._error: Exception | None = None

    def _poll(self) -> None:
        prev_t, prev_e = self._t0, self._e0
        try:
            while not self._stop.wait(self._interval):
                t, e = time.perf_counter(), self._read()
                self._peak = max(self._peak, (e - prev_e) / (t - prev_t))
                prev_t, prev_e = t, e
        except Exception as exc:  # reported as the reason, never swallowed
            self._error = exc

    def start(self) -> None:
        self._t0, self._e0 = time.perf_counter(), self._read()
        self._thread.start()

    def stop(self) -> PowerStats:
        self._stop.set()
        self._thread.join()
        if self._error is not None:
            raise SensorUnavailableError(f"sensor read failed during the window: {self._error}")
        t, e = time.perf_counter(), self._read()
        if t <= self._t0:
            raise SensorUnavailableError("zero-length measurement window")
        mean = (e - self._e0) / (t - self._t0)
        return PowerStats(mean_w=mean, peak_w=max(self._peak, mean))


class CounterBackend:
    """Backend base: subclasses implement ``_open`` returning a cumulative-joules reader."""

    measured = True

    def __init__(self) -> None:
        self.unavailable_reason: str | None = None
        self._sampler: IntervalSampler | None = None

    def _open(self) -> Callable[[], float]:
        raise NotImplementedError

    def probe(self) -> str | None:
        """``None`` when the sensor opens, else the reason it does not (host-side, once)."""
        try:
            self._open()
        except (SensorUnavailableError, OSError) as exc:
            return str(exc)
        return None

    def start(self) -> None:
        try:
            self._sampler = IntervalSampler(self._open())
            self._sampler.start()
        except (SensorUnavailableError, OSError) as exc:
            self._sampler, self.unavailable_reason = None, str(exc)

    def stop(self) -> PowerStats | None:
        if self._sampler is None:
            return None
        try:
            return self._sampler.stop()
        except (SensorUnavailableError, OSError) as exc:
            self.unavailable_reason = str(exc)
            return None
