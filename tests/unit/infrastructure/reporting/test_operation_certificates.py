"""The report reads the certificates the calibration operations wrote into their output manifests."""

import pytest

from spectramr.infrastructure.reporting.operation_certificates import operation_certificates
from tests.fixtures.calibration_cohort import Scale, cohort
from tests.unit.infrastructure.checkpoint_ops._calibration_support import run_through_runner

pytestmark = pytest.mark.unit

BLOCK = {"beta": 0.2, "delta": 0.05, "n_calibration": 10, "seed": 0}


def _chd_checkpoint(tmp_path, monkeypatch):
    """A checkpoint written by the real runner: ``<run0>/operations/r2_chd/checkpoints/step_00000001.pt``."""
    _, _, out = run_through_runner(
        tmp_path, monkeypatch, "r2_chd", BLOCK, Scale(0.0), cohort(per_subject=8)
    )
    return out, tmp_path / "run0"


def test_the_report_source_collects_the_certificates_and_skips_an_unreadable_file(
    tmp_path, monkeypatch
):
    _, run = _chd_checkpoint(tmp_path, monkeypatch)
    bad = run / "operations" / "pac_bayes" / "checkpoints"
    bad.mkdir(parents=True)
    (bad / "best.pt").write_bytes(b"not a checkpoint")
    found = operation_certificates(run)
    assert set(found) == {"r2_chd"} and found["r2_chd"]["provenance"]["seed"] == 0
    assert operation_certificates(tmp_path / "empty") == {}


def test_certificate_summary_renders_from_the_report_source(tmp_path, monkeypatch):
    from spectramr.infrastructure.reporting.plotters.certificate_summary import (
        render_certificate_summary,
    )

    _, run = _chd_checkpoint(tmp_path, monkeypatch)
    out = tmp_path / "summary.png"
    render_certificate_summary(
        out, certificates=operation_certificates(run), formats=("png",), dpi=50
    )
    assert out.is_file()
