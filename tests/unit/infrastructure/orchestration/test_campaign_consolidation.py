"""The campaign-level consolidation report merged from the arms' run dirs, observed through ``release_rows``."""

import pytest

from spectramr.application.release_gate import release_rows
from spectramr.application.verify_run_checks import Status
from spectramr.infrastructure.orchestration.campaign_consolidation import emit_consolidation_report
from spectramr.infrastructure.orchestration.campaign_state import CampaignState
from spectramr.infrastructure.orchestration.campaign_status import ExperimentStatus
from spectramr.infrastructure.reporting.consolidation_report import (
    CandidateEntry,
    ConsolidationReport,
    ParentFile,
    ReportRow,
    SelectionBlock,
    write_consolidation_report,
)

pytestmark = pytest.mark.unit


def _report(seed: int, *, shared: bool = False) -> ConsolidationReport:
    names = ("raw", "ema") if shared else ("swa",)
    cands = tuple(
        CandidateEntry(
            name=n,
            part="generator",
            weight_checksum="same" if shared else f"c{seed}",
            status="evaluated",
        )
        for n in names
    )
    rows = tuple(
        ReportRow(
            candidate=n,
            kind=k,
            split_tag="val",
            metric="psnr",
            mean=30.0,
            std=0.0,
            n_subjects=1,
            seed=seed,
        )
        for n in names
        for k in ("id", "ood")
    )
    sel = SelectionBlock(metric="psnr", mode="max", split="val", winner=names[0], reason="r")
    return ConsolidationReport(
        parent=ParentFile(path="p.pt", fingerprint="f"), selection=sel, candidates=cands, rows=rows
    )


def _campaign(tmp_path, reports: dict[str, ConsolidationReport | None]) -> CampaignState:
    exps = []
    for name, rep in reports.items():
        run = tmp_path / name
        run.mkdir()
        if rep is not None:
            write_consolidation_report(run, rep)
        exps.append(
            ExperimentStatus(name=name, config_path=str(run / "absent.yaml"), output_dir=str(run))
        )
    return CampaignState(campaign_name="c", campaign_dir=str(tmp_path), experiments=exps)


def _row(tmp_path):
    return next(r for r in release_rows(tmp_path) if r.check == "consolidation")


def test_arm_reports_merge_into_the_campaign_report_the_gate_reads(tmp_path):
    assert _row(tmp_path).status is Status.SKIP
    state = _campaign(tmp_path, {f"s{i}": _report(i) for i in range(3)} | {"missing": None})
    assert emit_consolidation_report(state) == tmp_path / "consolidation_report.json"
    assert _row(tmp_path).status is Status.PASS


def test_an_arm_with_a_finding_fails_the_row_and_too_few_arms_fail_on_seeds(tmp_path):
    state = _campaign(
        tmp_path, {"a": _report(0), "b": _report(1), "c": _report(2), "d": _report(3, shared=True)}
    )
    emit_consolidation_report(state)
    row = _row(tmp_path)
    assert row.status is Status.FAIL and any("share weight checksum" in f for f in row.observed)


def test_no_arm_report_writes_nothing(tmp_path):
    assert emit_consolidation_report(_campaign(tmp_path, {"a": None})) is None
    assert _row(tmp_path).status is Status.SKIP


def test_a_declared_candidate_no_arm_produced_fails(tmp_path):
    cfg = tmp_path / "op.yaml"
    cfg.write_text("operation: soup_uniform\nsources: [x.pt]\n")
    state = _campaign(tmp_path, {f"s{i}": _report(i) for i in range(3)})
    state.experiments[0] = state.experiments[0].model_copy(update={"config_path": str(cfg)})
    emit_consolidation_report(state)
    row = _row(tmp_path)
    assert row.status is Status.FAIL and any(
        "declared candidate 'soup_uniform'" in f for f in row.observed
    )


def test_the_ood_gate_skip_names_where_the_real_check_will_read(tmp_path):
    row = next(r for r in release_rows(tmp_path) if r.check == "ood_gate")
    assert (
        row.status is Status.SKIP and "operations/fit_ood_gate/operation_report.json" in row.reason
    )
