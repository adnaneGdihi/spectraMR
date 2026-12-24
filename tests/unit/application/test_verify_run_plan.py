"""``verify-run`` checks the arm's ``PLAN.bend``: one row per intent, and no unchecked plan reads as agreeing."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from spectramr.application import verify_run as verify_run_module
from spectramr.application.verify_run import render_table, verify_run
from spectramr.application.verify_run_checks import Status
from spectramr.application.verify_run_plan import PLAN_CHECK, plan_check
from spectramr.infrastructure.validation.plan_facts import plan_bend
from spectramr.infrastructure.validation.plan_facts.plan_bend import BEND_ABSENT, PlanVerdict
from spectramr.infrastructure.validation.plan_facts.plan_parts import PLAN_PARTS, render_parts
from tests.fixtures.verify_run_dirs import clean_run
from tests.unit.infrastructure.validation.plan_facts.plan_cases import PLANTED
from tests.unit.infrastructure.validation.plan_facts.plan_cases import kspace as clean

_HAVE_BEND = shutil.which("bend") or (Path.home() / ".bend" / "bin" / "bend").is_file()
LOSSES = "declared_losses_reach"
#: The intents the clean (non-k-space) arm renders; the DC intent is omitted for it.
APPLIES = tuple(p.name for p, _ in render_parts(clean()))


def _plan_rows(report):
    return {r.subject: r for r in report.rows if r.check == PLAN_CHECK}


def _run_with(monkeypatch, tmp_path: Path, facts) -> Path:
    """A clean run whose recomputed ``ArmFacts`` are ``facts``."""
    monkeypatch.setattr(verify_run_module, "_recompute_from", lambda resolved: lambda: facts)
    return clean_run(tmp_path / "run")


def test_no_arm_facts_leaves_every_intent_unverified_and_exit_0(tmp_path: Path) -> None:
    report = verify_run(clean_run(tmp_path / "run"))
    rows = _plan_rows(report)
    assert list(rows) == list(PLAN_PARTS)
    assert all(r.status is Status.UNVERIFIED and "no ArmFacts" in r.reason for r in rows.values())
    assert report.exit_code == 0, render_table(report)
    assert report.plan_unverified == tuple(PLAN_PARTS) and report.plan_verdict == "partial"
    assert verify_run(clean_run(tmp_path / "strict"), strict=True).exit_code == 2


def _hide_bend(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setenv("HOME", str(tmp_path / "empty"))


def test_a_missing_bend_is_unverified_loudly_and_the_other_checks_decide(
    monkeypatch, tmp_path
) -> None:
    _hide_bend(monkeypatch, tmp_path)
    report = verify_run(_run_with(monkeypatch, tmp_path, clean()))
    rows = _plan_rows(report)
    assert list(rows) == list(APPLIES)
    assert all(r.status is Status.UNVERIFIED and r.reason == BEND_ABSENT for r in rows.values())
    assert report.exit_code == 0 and report.plan_verdict == "partial", render_table(report)
    assert "PLAN.bend PARTIAL: bend not installed" in render_table(report)
    assert report.plan_unverified == APPLIES
    assert report.plan_bend is not None and "import Base" in report.plan_bend


def test_a_missing_bend_fails_a_strict_run(monkeypatch, tmp_path) -> None:
    _hide_bend(monkeypatch, tmp_path)
    report = verify_run(_run_with(monkeypatch, tmp_path, clean()), strict=True)
    assert report.exit_code == 2 and "PLAN.bend partial (strict)" in report.message


def test_a_disagreeing_row_still_exits_1_without_bend(monkeypatch, tmp_path) -> None:
    _hide_bend(monkeypatch, tmp_path)
    run = _run_with(monkeypatch, tmp_path, clean())
    trace = json.loads((run / "step0_trace.json").read_text())
    trace["train"]["models"]["generator"]["class"] = "spectramr.models.swapped.Other"
    (run / "step0_trace.json").write_text(json.dumps(trace))
    assert verify_run(run).exit_code == 1


def test_a_timeout_is_unverified_and_not_success(monkeypatch, tmp_path) -> None:
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("bend", 600)

    monkeypatch.setattr(plan_bend, "_bend_binary", lambda: "/nonexistent/bend")
    monkeypatch.setattr(plan_bend.subprocess, "run", timeout)
    report = verify_run(_run_with(monkeypatch, tmp_path, clean()))
    assert {r.status for r in _plan_rows(report).values()} == {Status.UNVERIFIED}
    assert report.exit_code == 2


def _verdict(**kw) -> PlanVerdict:
    base = {
        "failed": (),
        "unverified": (),
        "output": "",
        "passed": (),
        "reasons": {},
    }
    return PlanVerdict(**{**base, **kw})


def test_a_refuted_intent_is_a_fail_row(monkeypatch) -> None:
    others = tuple(n for n in APPLIES if n != LOSSES)
    monkeypatch.setattr(
        plan_bend, "check_plan", lambda facts: _verdict(failed=(LOSSES,), passed=others)
    )
    check = plan_check(clean())
    rows = {r.subject: r.status for r in check.rows}
    assert rows == {n: Status.FAIL if n == LOSSES else Status.PASS for n in APPLIES}
    assert check.verdict == "failed" and check.notice is None


def test_an_intent_the_kernel_reports_nothing_for_is_unverified(monkeypatch) -> None:
    monkeypatch.setattr(plan_bend, "check_plan", lambda facts: _verdict(passed=(LOSSES,)))
    rows = {r.subject: r.status for r in plan_check(clean()).rows}
    assert rows[LOSSES] is Status.PASS
    assert [s for n, s in rows.items() if n != LOSSES] == [Status.UNVERIFIED] * (len(APPLIES) - 1)
    assert plan_check(clean()).verdict == "partial"


def test_one_unverified_intent_is_partial_and_fails_only_a_strict_run(
    monkeypatch, tmp_path
) -> None:
    others = tuple(n for n in APPLIES if n != LOSSES)
    verdict = _verdict(unverified=(LOSSES,), passed=others, reasons={LOSSES: "unstated"})
    monkeypatch.setattr(plan_bend, "check_plan", lambda facts: verdict)
    run = _run_with(monkeypatch, tmp_path, clean())
    report = verify_run(run)
    assert (report.plan_verdict, report.exit_code) == ("partial", 0), render_table(report)
    assert report.notice == f"PLAN.bend PARTIAL: unverified intents: {LOSSES}"
    assert verify_run(run, strict=True).exit_code == 2


def test_every_intent_proven_passes_a_strict_run(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(plan_bend, "check_plan", lambda facts: _verdict(passed=APPLIES))
    report = verify_run(_run_with(monkeypatch, tmp_path, clean()), strict=True)
    assert (report.plan_verdict, report.exit_code, report.notice) == ("proven", 0, None)


needs_bend = pytest.mark.skipif(not _HAVE_BEND, reason="bend is not installed")


@pytest.mark.formal
@needs_bend
def test_a_loss_that_does_not_reach_fails_its_row_and_exits_1(monkeypatch, tmp_path) -> None:
    report = verify_run(_run_with(monkeypatch, tmp_path, PLANTED[LOSSES](clean())))
    rows = {n: r.status for n, r in _plan_rows(report).items()}
    assert rows == {n: Status.FAIL if n == LOSSES else Status.PASS for n in APPLIES}
    assert report.exit_code == 1, render_table(report)


@pytest.mark.formal
@needs_bend
def test_a_clean_plan_passes_every_row_and_exits_0(monkeypatch, tmp_path) -> None:
    report = verify_run(_run_with(monkeypatch, tmp_path, clean()))
    assert {r.status for r in _plan_rows(report).values()} == {Status.PASS}
    assert report.exit_code == 0, render_table(report)
