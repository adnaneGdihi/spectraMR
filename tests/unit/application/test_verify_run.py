"""``verify_run``: trace selection, exit codes, and the facts' two sources."""

from __future__ import annotations

import json
from pathlib import Path

from spectramr.application.verify_run import FactView, render_table, select_trace, verify_run
from spectramr.application.verify_run_checks import ABSENT, Status
from tests.fixtures.verify_run_dirs import clean_parts, clean_run, write_run


def _rows(report, check):
    return [r for r in report.rows if r.check == check]


def test_clean_run_agrees(tmp_path: Path) -> None:
    report = verify_run(clean_run(tmp_path / "run"))
    assert report.exit_code == 0, render_table(report)
    assert not [r for r in report.rows if r.status is Status.FAIL]


def test_no_trace_exits_2(tmp_path: Path) -> None:
    facts, _trace, prov = clean_parts()
    report = verify_run(write_run(tmp_path / "run", facts, None, prov))
    assert report.exit_code == 2
    assert "no step-0 trace" in report.message


def test_recorder_error_exits_2(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    trace["status"] = "recorder_error"
    trace["errors"] = ["collect: boom"]
    report = verify_run(write_run(tmp_path / "run", facts, trace, prov))
    assert report.exit_code == 2
    assert "recorder failed" in report.message


def test_unknown_schema_version_exits_2(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    trace["schema_version"] = 1
    assert verify_run(write_run(tmp_path / "run", facts, trace, prov)).exit_code == 2


def test_unknown_term_status_exits_2_not_1(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    trace["train"]["loss_terms"]["l1"]["status"] = "maybe"
    assert verify_run(write_run(tmp_path / "run", facts, trace, prov)).exit_code == 2


def test_resume_trace_picked_by_integer_start(tmp_path: Path) -> None:
    run = clean_run(tmp_path / "run")
    _facts, trace, _prov = clean_parts()
    for start in (9000, 10000):
        (run / f"step0_trace.resume_{start}.json").write_text(json.dumps(trace))
    # Lexically "resume_9000" sorts after "resume_10000"; the latest segment is 10000.
    assert select_trace(run).name == "step0_trace.resume_10000.json"


def test_resume_trace_is_the_one_compared(tmp_path: Path) -> None:
    run = clean_run(tmp_path / "run")
    _facts, trace, _prov = clean_parts()
    trace["train"]["models"]["generator"]["class"] = "spectramr.models.other.Other"
    (run / "step0_trace.resume_500.json").write_text(json.dumps(trace))
    report = verify_run(run)
    assert report.trace_path.endswith("step0_trace.resume_500.json")
    assert report.exit_code == 1


def test_trace_override(tmp_path: Path) -> None:
    run = clean_run(tmp_path / "run")
    report = verify_run(run, run / "missing.json")
    assert report.exit_code == 2


def test_absent_fact_is_unverified_never_pass(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    del facts["model"], facts["domain"]
    report = verify_run(write_run(tmp_path / "run", facts, trace, prov))
    (model,) = _rows(report, "model_class")
    (domain,) = _rows(report, "output_domain")
    assert model.status is Status.UNVERIFIED and domain.status is Status.UNVERIFIED
    # No _declared block, so the recompute cannot fill the gap either; it says so.
    assert "could not be recomputed" in model.reason
    assert report.exit_code == 0


def test_unrecognised_facts_shape_is_unverified(tmp_path: Path) -> None:
    _facts, trace, prov = clean_parts()
    report = verify_run(write_run(tmp_path / "run", "PLAN.bend text", trace, prov))
    (model,) = _rows(report, "model_class")
    assert model.status is Status.UNVERIFIED
    assert "_facts is a str" in model.reason


def test_fact_view_prefers_facts_then_recomputed() -> None:
    class Arm:
        class strategy:  # noqa: N801
            resolved = "a.B"

    view = FactView({"metrics": {"selected": ["psnr"]}}, lambda: Arm)
    assert view.get("metrics_selected") == (["psnr"], "_facts")
    assert view.get("strategy_class") == ("a.B", "recomputed")
    assert view.get("model_class")[0] is ABSENT


def test_render_table_lists_columns(tmp_path: Path) -> None:
    text = render_table(verify_run(clean_run(tmp_path / "run")))
    header = next(line for line in text.splitlines() if line.startswith("check"))
    assert header.split() == [
        "check",
        "subject",
        "declared",
        "observed",
        "status",
        "source",
        "reason",
    ]
    assert text.splitlines()[-1].startswith("exit 0")


def test_string_metric_selection_is_unrecognised_not_letters(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    facts["metrics"]["selected"] = "psnr"
    report = verify_run(write_run(tmp_path / "run", facts, trace, prov))
    (row,) = _rows(report, "metric")
    assert row.status is Status.UNVERIFIED and "unrecognised shape" in row.reason


def test_dict_loss_entries_are_unrecognised(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    facts["losses"]["entries"] = [{"list": "losses.reconstruction", "name": "l1"}]
    report = verify_run(write_run(tmp_path / "run", facts, trace, prov))
    (row,) = _rows(report, "loss")
    assert row.status is Status.UNVERIFIED


def test_malformed_trace_exits_2_through_the_cli(tmp_path: Path) -> None:
    from spectramr.cli.app import main

    facts, trace, prov = clean_parts()
    trace["train"]["models"] = ["generator"]
    assert main(["verify-run", str(write_run(tmp_path / "run", facts, trace, prov))]) == 2


ARM = (
    Path(__file__).resolve().parents[3]
    / "experiments/inprogress/self_supervised/ssdu_m4raw_r4.yaml"
)


def test_recomputed_facts_from_a_real_arm(tmp_path: Path, monkeypatch) -> None:
    """A run without ``_facts`` recomputes ArmFacts from ``_declared``; one with it reads ``_facts``."""
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.validation.plan_facts import plan_bend
    from spectramr.infrastructure.validation.plan_facts import extract_facts
    from spectramr.infrastructure.validation.plan_facts.plan_parts import PLAN_PARTS, render_parts

    # The kernel is exercised in test_verify_run_plan.py; here only the facts' sources are.
    proven = plan_bend.PlanVerdict((), (), "", passed=tuple(PLAN_PARTS))
    monkeypatch.setattr(plan_bend, "check_plan", lambda facts: proven)
    from spectramr.infrastructure.validation.resolved_config_artifact import (
        build_resolved_config_payload,
    )

    _facts, trace, prov = clean_parts()
    payload = build_resolved_config_payload(TrainingSettings.from_yaml(ARM))
    # A run written before the `_facts` stamp: only `_declared` is there to recompute from.
    unstamped = {k: v for k, v in payload.items() if k != "_facts"}
    assert "_facts" in payload
    for name, data, source in (("old", unstamped, "recomputed"), ("new", payload, "_facts")):
        run = write_run(tmp_path / name, None, trace, prov)
        (run / "resolved_config.json").write_text(json.dumps(data, default=str))
        report = verify_run(run)
        for check in ("strategy_class", "loss", "metric"):
            declared = [r for r in _rows(report, check) if r.declared is not None]
            assert declared and all(r.source == source for r in declared), (check, source)
        (strategy,) = _rows(report, "strategy_class")
        assert strategy.declared.endswith("SSDUReconstructionStrategy")
    assert report.plan_bend is not None and "import Base" in report.plan_bend
    # The arm is no k-space arm, so the intents that apply only to one are omitted.
    applies = [p.name for p, _ in render_parts(extract_facts(TrainingSettings.from_yaml(ARM)))]
    assert [r.subject for r in _rows(report, "plan")] == applies
