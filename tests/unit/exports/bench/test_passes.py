"""Q8: the workload runs once per planned pass; counters are read or their absence is stated."""

import pytest

from spectramr.exports.bench import capability
from spectramr.exports.bench.capability import probe_capabilities
from spectramr.exports.bench.event_plan import plan_events
from spectramr.exports.bench.passes import run_passes

from ._fake_papi import binding

pytestmark = pytest.mark.unit
EV = ("PAPI_TOT_INS", "PAPI_TOT_CYC")


def test_one_workload_run_per_pass_with_counters_read(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(capability, "SELINUX_ENFORCE", tmp_path / "e")
    b = binding(conflicts=[EV])
    plan = plan_events(EV, b, probe_capabilities(b, EV))
    calls = []
    first, watts, done = run_passes(plan, b, None, lambda: calls.append(1) or len(calls))
    assert len(calls) == 2 and first == 1 and watts is None
    assert [p.measured for p in done.passes] == [{"PAPI_TOT_INS": 7.0}, {"PAPI_TOT_CYC": 7.0}]
    assert all(p.not_measured_reason is None for p in done.passes)


def test_an_empty_plan_still_runs_the_workload_once() -> None:
    plan = plan_events((), None, probe_capabilities(None, ()))
    calls = []
    run_passes(plan, None, None, lambda: calls.append(1))
    assert len(calls) == 1
