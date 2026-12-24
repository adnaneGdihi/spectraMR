"""Q8/G13: the event planner places events in compatible passes or refuses them with a reason."""

import pytest
from pydantic import ValidationError

from spectramr.exports.bench import capability
from spectramr.exports.bench.capability import probe_capabilities
from spectramr.exports.bench.event_plan import EventPlan, PassPlan, plan_events

from ._fake_papi import binding

pytestmark = pytest.mark.unit
EV = ("PAPI_TOT_INS", "PAPI_TOT_CYC", "PAPI_L1_DCM")


@pytest.fixture(autouse=True)
def _host(tmp_path, monkeypatch):
    monkeypatch.setattr(capability, "SELINUX_ENFORCE", tmp_path / "enforce")
    monkeypatch.setattr(capability, "PERF_PARANOID", tmp_path / "paranoid")
    monkeypatch.setattr(capability.shutil, "which", lambda name: None)


def _plan(events, single_run=False, **kw):
    b = binding(**kw)
    return plan_events(events, b, probe_capabilities(b, events), single_run), b


def test_compatible_events_share_one_pass_and_the_probe_eventsets_are_destroyed() -> None:
    plan, b = _plan(EV)
    assert [p.events for p in plan.passes] == [list(EV)] and plan.refused == {}
    assert len(b.low.destroyed) == len(b.low.sets)


def test_an_unavailable_event_is_refused_with_its_reason() -> None:
    plan, _ = _plan(EV, missing={"PAPI_L1_DCM"})
    assert "does not exist" in plan.refused["PAPI_L1_DCM"]
    assert plan.passes[0].events == list(EV[:2])


def test_conflicting_events_are_split_into_two_passes() -> None:
    plan, _ = _plan(EV, conflicts=[("PAPI_TOT_INS", "PAPI_TOT_CYC")])
    assert [p.events for p in plan.passes] == [["PAPI_TOT_INS", "PAPI_L1_DCM"], ["PAPI_TOT_CYC"]]


def test_more_events_than_counters_are_split_by_the_counter_count() -> None:
    plan, _ = _plan(EV, hwctrs=2)
    assert [len(p.events) for p in plan.passes] == [2, 1]


def test_single_run_refuses_what_does_not_fit_and_names_why() -> None:
    plan, _ = _plan(EV, single_run=True, hwctrs=2)
    assert plan.max_passes == 1 and len(plan.passes) == 1
    assert "single run requested" in plan.refused["PAPI_L1_DCM"]
    assert "2 hardware counters" in plan.refused["PAPI_L1_DCM"]


def test_the_pass_count_is_capped_and_named() -> None:
    b = binding(hwctrs=1)
    plan = plan_events(EV, b, probe_capabilities(b, EV), max_passes=2)
    assert len(plan.passes) == 2 and "pass cap 2 reached" in plan.refused["PAPI_L1_DCM"]


def test_an_selinux_denial_refuses_every_event_with_the_denial_text(tmp_path) -> None:
    (tmp_path / "enforce").write_text("1")
    plan, _ = _plan(EV, denied=set(EV))
    assert plan.passes == [] and set(plan.refused) == set(EV)
    assert all("Permission denied" in r and "ausearch" in r for r in plan.refused.values())


def test_without_pypapi_everything_is_refused() -> None:
    plan = plan_events(EV, None, probe_capabilities(None, EV))
    assert plan.passes == [] and all("pypapi" in r for r in plan.refused.values())


def test_a_component_event_does_not_count_against_core_counters() -> None:
    events = ("PAPI_TOT_INS", "rapl:::PACKAGE_ENERGY:PACKAGE0")
    plan, _ = _plan(events, hwctrs=1)
    assert len(plan.passes) == 1 and plan.refused == {}


@pytest.mark.parametrize("bad", [{"requested": ["a", "b"]}, {"max_passes": 0}])
def test_a_plan_that_drops_an_event_or_exceeds_the_cap_is_rejected(bad) -> None:
    good = {
        "requested": ["a"],
        "passes": [PassPlan(index=0, events=["a"], measured={}, not_measured_reason="x")],
        "refused": {},
        "max_passes": 1,
        "single_run": False,
    }
    EventPlan(**good)
    with pytest.raises(ValidationError):
        EventPlan(**{**good, **bad})
