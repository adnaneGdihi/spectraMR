"""SPEC-LIFECYCLE-001 C6: the consolidation report and its checks."""

import pytest

from spectramr.infrastructure.reporting import consolidation_report as cr

CANDS = ("raw", "ema")


def _report(*, ema_checksum="b", ood_for=("raw", "ema"), seeds=(0, 1, 2), winner="ema", refuse=()):
    cands = tuple(
        cr.CandidateEntry(
            name=n,
            part="generator" if n == "raw" else "ema",
            weight_checksum="a" if n == "raw" else ema_checksum,
            status="refused" if n in refuse else "evaluated",
            refusal_reason="barrier" if n in refuse else None,
        )
        for n in CANDS
    )
    rows = tuple(
        cr.ReportRow(
            candidate=n,
            kind=k,
            split_tag="id" if k == "id" else "shift",
            metric="psnr",
            mean=30.0,
            std=0.5,
            n_subjects=10,
            seed=s,
        )
        for n in CANDS
        for k in ("id", "ood")
        if k == "id" or n in ood_for
        for s in seeds
        if n not in refuse
    )
    return cr.ConsolidationReport(
        parent=cr.ParentFile(path="runs/p/checkpoints/best.pt", fingerprint="fp"),
        selection=cr.SelectionBlock(
            metric="psnr", mode="max", split="val", winner=winner, reason="higher"
        ),
        candidates=cands,
        rows=rows,
    )


def test_the_report_is_frozen_and_versioned():
    report = _report()
    assert report.schema_version == 1
    with pytest.raises(ValueError):
        report.parent = None  # type: ignore[misc]


def test_a_missing_report_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        cr.load_consolidation_report(tmp_path)


def test_a_complete_report_has_no_findings():
    assert cr.consolidation_findings(_report(), declared=CANDS) == []


def test_equal_raw_and_ema_checksums_are_flagged():
    findings = cr.consolidation_findings(_report(ema_checksum="a"), declared=CANDS)
    assert any("checksum" in f for f in findings)


def test_a_declared_candidate_with_neither_a_row_nor_a_refusal_is_flagged():
    findings = cr.consolidation_findings(_report(), declared=(*CANDS, "swa"))
    assert any("swa" in f for f in findings)


def test_a_winner_that_is_not_a_candidate_is_flagged():
    findings = cr.consolidation_findings(_report(winner="soup_greedy"), declared=CANDS)
    assert any("soup_greedy" in f for f in findings)


def test_an_evaluated_candidate_without_an_ood_row_is_flagged():
    findings = cr.consolidation_findings(_report(ood_for=("raw",)), declared=CANDS)
    assert any("ema" in f and "OOD" in f for f in findings)


def test_fewer_than_three_seeds_is_flagged():
    findings = cr.consolidation_findings(_report(seeds=(0, 1)), declared=CANDS)
    assert any("seed" in f for f in findings)


def test_appended_ood_rows_refuse_on_a_weight_checksum_mismatch(tmp_path):
    cr.write_consolidation_report(tmp_path, _report())  # the plant needs a report to append to
    row = cr.ReportRow(
        candidate="ema",
        kind="ood",
        split_tag="shift",
        metric="psnr",
        mean=1.0,
        std=0.1,
        n_subjects=3,
        seed=0,
    )
    with pytest.raises(cr.WeightChecksumMismatchError):
        cr.append_ood_rows(tmp_path, (row,), weight_checksums={"ema": "not-the-recorded-one"})
