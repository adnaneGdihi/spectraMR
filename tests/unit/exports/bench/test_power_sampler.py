"""Q8: wrap handling and window power from a cumulative energy counter."""

import time

import pytest

from spectramr.exports.bench.power_sampler import (
    CounterBackend,
    IntervalSampler,
    SensorUnavailableError,
    WrappingCounter,
)

pytestmark = pytest.mark.unit


def test_a_counter_wrap_adds_the_remaining_range_not_a_negative_delta() -> None:
    counter = WrappingCounter(max_range=100.0)
    assert [counter.update(v) for v in (90.0, 10.0, 30.0)] == [0.0, 20.0, 40.0]


def test_the_sampler_reports_mean_and_peak_of_a_constant_rate_counter() -> None:
    t0 = time.perf_counter()
    sampler = IntervalSampler(lambda: 10.0 * (time.perf_counter() - t0), interval_s=0.005)
    sampler.start()
    time.sleep(0.05)
    stats = sampler.stop()
    assert stats.mean_w == pytest.approx(10.0, rel=0.05)
    assert stats.peak_w >= stats.mean_w


def test_a_read_failure_inside_the_window_is_a_reason_not_a_number() -> None:
    class Failing(CounterBackend):
        def _open(self):
            calls = iter(range(2))

            def read() -> float:
                if next(calls, None) is None:
                    raise PermissionError("denied")
                return 0.0

            return read

    backend = Failing()
    backend.start()
    time.sleep(0.2)
    assert backend.stop() is None
    assert backend.unavailable_reason and "denied" in backend.unavailable_reason


def test_an_unopenable_sensor_gives_no_stats_and_its_reason() -> None:
    class Absent(CounterBackend):
        def _open(self):
            raise SensorUnavailableError("nothing here")

    backend = Absent()
    backend.start()
    assert backend.stop() is None and backend.unavailable_reason == "nothing here"


def test_probe_returns_the_reason_or_none() -> None:
    class Absent(CounterBackend):
        def _open(self):
            raise SensorUnavailableError("no sensor here")

    class Present(CounterBackend):
        def _open(self):
            return lambda: 0.0

    assert Absent().probe() == "no sensor here" and Present().probe() is None
