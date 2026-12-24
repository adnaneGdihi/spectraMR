"""Q8: the prototype power backends."""

import pytest

from spectramr.exports.bench.power import PowerStats
from spectramr.exports.bench.power_proto import FakeBackend

pytestmark = pytest.mark.unit


def test_the_fake_backend_reports_a_constant_window() -> None:
    backend = FakeBackend()
    backend.start()
    stats = backend.stop()
    assert isinstance(stats, PowerStats)
    assert stats.mean_w == stats.peak_w > 0
    assert backend.measured is False
    assert backend.unavailable_reason  # a test double states that it is not a measurement
