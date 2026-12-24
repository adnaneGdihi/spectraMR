"""The ``consolidation`` release-gate row (SPEC-LIFECYCLE-001 C6, X9)."""

import pytest

from spectramr.application.consolidation_gate import consolidation_row
from spectramr.application.verify_run_checks import Status
from spectramr.infrastructure.reporting.consolidation_report import (
    CandidateEntry,
    ConsolidationReport,
    ParentFile,
    ReportRow,
    SelectionBlock,
    write_consolidation_report,
)

pytestmark = pytest.mark.unit


def _report(*, ood: bool, seeds: int) -> ConsolidationReport:
    rows = [
        ReportRow(
            candidate="swa",
            kind=k,
            split_tag="val",
            metric="psnr",
            mean=30.0,
            std=0.0,
            n_subjects=1,
            seed=s,
        )
        for s in range(seeds)
        for k in (("id", "ood") if ood else ("id",))
    ]
    return ConsolidationReport(
        parent=ParentFile(path="p.pt", fingerprint="f"),
        selection=SelectionBlock(metric="psnr", mode="max", split="val", winner="swa", reason="r"),
        candidates=(
            CandidateEntry(name="swa", part="generator", weight_checksum="c", status="evaluated"),
        ),
        rows=tuple(rows),
    )


def test_absent_and_malformed_reports_skip_visibly(tmp_path):
    assert consolidation_row(tmp_path).status is Status.SKIP
    (tmp_path / "consolidation_report.json").write_text("{}")
    row = consolidation_row(tmp_path)
    assert row.status is Status.SKIP and "malformed" in row.reason


def test_a_report_without_an_ood_row_or_enough_seeds_fails(tmp_path):
    write_consolidation_report(tmp_path, _report(ood=False, seeds=1))
    row = consolidation_row(tmp_path)
    assert row.status is Status.FAIL and any("OOD" in f for f in row.observed)


def test_a_complete_report_passes(tmp_path):
    write_consolidation_report(tmp_path, _report(ood=True, seeds=3))
    assert consolidation_row(tmp_path).status is Status.PASS
