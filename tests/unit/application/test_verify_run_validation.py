"""Planted validation disagreements: metrics and held-out levels against the first pass."""

from __future__ import annotations

from pathlib import Path

from spectramr.application.verify_run import verify_run
from spectramr.application.verify_run_checks import Status
from tests.fixtures.verify_run_dirs import clean_parts, write_run


def _run(tmp_path: Path, facts, trace, prov):
    return verify_run(write_run(tmp_path / "run", facts, trace, prov))


def _row(report, check, subject=None):
    rows = [r for r in report.rows if r.check == check and subject in (None, r.subject)]
    assert len(rows) == 1, rows
    return rows[0]


def test_declared_metric_missing_fails(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    trace["validation"]["metric_keys"].remove("val_ssim")
    report = _run(tmp_path, facts, trace, prov)
    assert _row(report, "metric", "ssim").status is Status.FAIL
    assert report.exit_code == 1


def test_extra_metric_is_reported_not_failed(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    trace["validation"]["metric_keys"].append("val_nmse")
    report = _run(tmp_path, facts, trace, prov)
    assert _row(report, "metric", "extra").observed == ["val_nmse"]
    assert report.exit_code == 0


def test_validation_not_run_leaves_metrics_unverified(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    trace["validation"] = {"status": "not_run"}
    report = _run(tmp_path, facts, trace, prov)
    assert _row(report, "metric", "psnr").status is Status.UNVERIFIED
    assert report.exit_code == 0


def test_held_out_level_missing_fails(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    trace["validation"]["metric_keys"].remove("val_psnr_heldout_x2")
    report = _run(tmp_path, facts, trace, prov)
    assert _row(report, "held_out", "severity x2").status is Status.FAIL
    assert report.exit_code == 1


def test_held_out_level_added_fails(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    trace["validation"]["metric_keys"].append("val_psnr_valtwin_x1.5")
    report = _run(tmp_path, facts, trace, prov)
    assert _row(report, "held_out", "valtwin_x x1.5").status is Status.FAIL


def _accel_prov(prov, metric_key="val_<m>_heldout_<R>x"):
    entry = {"key": "k", "levels": [8.0]}
    if metric_key:
        entry["metric_key"] = metric_key
    prov["held_out_eval"] = {"acceleration": entry}


def test_acceleration_rung_present_passes(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    _accel_prov(prov)
    trace["validation"]["metric_keys"] = ["val_psnr", "val_ssim", "val_psnr_heldout_8x"]
    report = _run(tmp_path, facts, trace, prov)
    assert _row(report, "held_out", "acceleration x8").status is Status.PASS
    assert report.exit_code == 0


def test_acceleration_rung_absent_fails(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    _accel_prov(prov)
    trace["validation"]["metric_keys"] = ["val_psnr", "val_ssim", "val_ood_8x_psnr"]
    report = _run(tmp_path, facts, trace, prov)
    assert _row(report, "held_out", "acceleration x8").status is Status.FAIL
    assert report.exit_code == 1


def test_acceleration_key_falls_back_to_the_shared_template(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    _accel_prov(prov, metric_key=None)
    trace["validation"]["metric_keys"] = ["val_psnr", "val_ssim", "val_psnr_heldout_8x"]
    assert _row(_run(tmp_path, facts, trace, prov), "held_out", "acceleration x8").status is (
        Status.PASS
    )


def test_unknown_held_out_kind_exits_2(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    prov["held_out_eval"] = {"noise": {"levels": [1.0]}}
    assert _run(tmp_path, facts, trace, prov).exit_code == 2


def test_empty_validation_fails_declared_metrics(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    trace["validation"] = {"status": "empty", "iteration": 0, "metric_keys": []}
    report = _run(tmp_path, facts, trace, prov)
    assert _row(report, "metric", "psnr").status is Status.FAIL
    assert report.exit_code == 1


def test_ood_readout_rungs_read_from_digital_twin(tmp_path: Path) -> None:
    facts, trace, prov = clean_parts()
    prov["digital_twin"] = {"ood_accelerations": [{"nominal": 16.0, "realised": 15.8}]}
    report = _run(tmp_path, facts, trace, prov)
    assert _row(report, "held_out", "ood_acceleration x16").status is Status.FAIL
    trace["validation"]["metric_keys"].append("val_ood_16x_psnr")
    report = verify_run(write_run(tmp_path / "run2", facts, trace, prov))
    assert report.exit_code == 0
