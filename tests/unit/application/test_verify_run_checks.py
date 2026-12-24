"""Planted disagreements: each one turns ``verify-run`` from exit 0 to the expected code."""

from __future__ import annotations

from pathlib import Path

import pytest

from spectramr.application.verify_run import verify_run
from spectramr.application.verify_run_checks import Status, term_key
from tests.fixtures.verify_run_dirs import clean_parts, write_run


def _run(tmp_path: Path, facts, trace, prov):
    return verify_run(write_run(tmp_path / "run", facts, trace, prov))


def _row(report, check, subject=None):
    rows = [r for r in report.rows if r.check == check and subject in (None, r.subject)]
    assert len(rows) == 1, rows
    return rows[0]


def test_model_class_swapped_fails(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    trace["train"]["models"]["generator"]["class"] = "spectramr.models.swapped.Other"
    report = _run(tmp_path, facts, trace, prov)
    assert _row(report, "model_class").status is Status.FAIL
    assert report.exit_code == 1


def test_strategy_swapped_fails(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    trace["train"]["strategy"] = "x.Other"
    assert _run(tmp_path, facts, trace, prov).exit_code == 1


def test_static_zero_weight_fails(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    trace["train"]["loss_terms"]["ssim"] = {
        "status": "fail",
        "reason": "zero weight: ['declared_zero']",
        "calls": 1,
        "weights": [0.0],
    }
    report = _run(tmp_path, facts, trace, prov)
    row = _row(report, "loss", "ssim")
    assert row.status is Status.FAIL and "declared_zero" in row.reason
    assert report.exit_code == 1


def test_warmup_zero_weight_is_unverified(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    trace["train"]["loss_terms"]["ssim"] = {
        "status": "unverified",
        "reason": "zero weight at this iteration: ['warmup']",
        "calls": 1,
        "weights": [0.0],
    }
    report = _run(tmp_path, facts, trace, prov)
    assert _row(report, "loss", "ssim").status is Status.UNVERIFIED
    assert report.exit_code == 0


def test_declared_term_missing_from_trace_fails(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    del trace["train"]["loss_terms"]["ssim"]
    report = _run(tmp_path, facts, trace, prov)
    assert _row(report, "loss", "ssim").status is Status.FAIL
    assert report.exit_code == 1


def test_declared_term_only_reported_is_unverified(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    del trace["train"]["loss_terms"]["l1"]
    report = _run(tmp_path, facts, trace, prov)
    row = _row(report, "loss", "l1")
    assert row.status is Status.UNVERIFIED and row.observed == ["g_l1"]
    assert report.exit_code == 0


def test_undeclared_stacked_term_is_added(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    trace["train"]["loss_terms"]["tv"] = {"status": "pass", "calls": 1, "weights": [0.5]}
    report = _run(tmp_path, facts, trace, prov)
    row = _row(report, "loss", "tv")
    assert row.status is Status.FAIL and row.reason.startswith("added")
    assert report.exit_code == 1


def test_undeclared_reported_key_is_not_added(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    report = _run(tmp_path, facts, trace, prov)
    assert not [r for r in report.rows if r.subject == "lr"]


def test_flipped_domain_fails(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    trace["train"]["generator_output"]["observed_domain"] = "complex"
    report = _run(tmp_path, facts, trace, prov)
    assert _row(report, "output_domain").status is Status.FAIL
    assert report.exit_code == 1


def test_kspace_without_interleave_flag_is_unverified(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    facts["domain"]["output_domain"] = "kspace"
    report = _run(tmp_path, facts, trace, prov)
    assert _row(report, "output_domain").status is Status.UNVERIFIED


def test_rank_mismatch_fails(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    trace["train"]["generator_output"]["spatial_rank"] = 3
    assert _run(tmp_path, facts, trace, prov).exit_code == 1


def test_paradigm_mismatch_fails(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    trace["train"]["declared"]["paradigm"] = "diffusion"
    assert _row(_run(tmp_path, facts, trace, prov), "paradigm").status is Status.FAIL


@pytest.mark.parametrize(("name", "key"), [("g_l1", "l1"), ("l1_loss", "l1"), ("l1", "l1")])
def test_term_key_reconciles_spellings(name: str, key: str) -> None:
    assert term_key(name) == term_key(key)
