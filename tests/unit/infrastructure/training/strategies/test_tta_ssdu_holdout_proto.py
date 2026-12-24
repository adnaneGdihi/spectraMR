"""SPEC-LIFECYCLE-001 F9: the per-step latency meter stays a strict-xfail prototype (needs a GPU run)."""

import subprocess
import sys
import textwrap

import pytest

from spectramr.infrastructure.training.strategies import tta_ssdu_holdout_proto as p


class _FakeEvent:
    elapsed_calls = 0
    sync_calls = 0

    def record(self) -> None:
        pass

    def synchronize(self) -> None:
        type(self).sync_calls += 1

    def elapsed_time(self, other: object) -> float:
        type(self).elapsed_calls += 1
        return 1.0


def test_the_latency_prototype_is_not_reachable_from_a_package_import():
    code = textwrap.dedent(
        """
        import sys
        import spectramr.infrastructure.training.strategies as s
        print("tta_ssdu_holdout_proto" in " ".join(sys.modules))
        """
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "False"


@pytest.mark.xfail(strict=True, raises=NotImplementedError, reason="SPEC-LIFECYCLE-001 F9")
def test_latency_is_read_once_per_validation_pass_not_once_per_step():
    _FakeEvent.elapsed_calls = _FakeEvent.sync_calls = 0
    meter = p.StepLatencyMeter(event_factory=_FakeEvent)
    for _ in range(5):
        meter.record_step()
    assert (_FakeEvent.sync_calls, _FakeEvent.elapsed_calls) == (0, 0)  # nothing read per step
    metrics = meter.read_once()
    assert set(metrics) == {"tta_step_latency_ms_mean", "tta_step_latency_ms_p95"}
    assert _FakeEvent.sync_calls == 1
