"""The Stage A calibration pass: sums around the single-call mean, the artifact, and its reader.

Sixteen synthetic subjects of two slices each (T1 and T2) run the real generation and scoring
methods of ``DiffusionTrainingStrategy`` under ``validation.sampling.residual.calibrate``; the
artifact the pass writes is then loaded by the residual seam and drawn from.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from spectramr.infrastructure.calibration.residual_calibration import calibration_path
from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy
from spectramr.infrastructure.training.strategies.residual_calibration_pass import (
    CalibrationRung,
    ResidualCalibrationPass,
)
from spectramr.infrastructure.training.strategies.residual_ensemble_seam import (
    ResidualEnsembleSeam,
)

from . import _residual_fixtures as fx
from ._diffusion_source import patch_noise_sigma_source
from .test_residual_ensemble_validation import _generate, _host, _score

SUBJECTS, BATCHES = 16, 2


@pytest.fixture(autouse=True)
def _whitened_source(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_noise_sigma_source(monkeypatch, lambda config: "whitened")


def _calibrate(
    tmp: Path, group=lambda s, b: [f"sub-{s:02d}"] * 2, unwhitener: torch.Tensor | None = None
) -> tuple[object, Path]:
    """Run the pass over the synthetic split; returns the host and the written artifact.

    ``unwhitener`` makes the arm whitened: the batches are the model (whitened) basis and the
    scoring frame is ``unwhitener`` times them.
    """
    host = None
    for s in range(SUBJECTS):
        for b in range(BATCHES):
            data = fx.batch(seed=100 * s + b)
            if host is None:
                host = _host(
                    tmp, data, mode="none", calibrate=True, whitened=unwhitener is not None
                )
                calibration_path(host.residual_checkpoint).unlink()
            host._measurement_noise_sigma.return_value = data["sigma"]
            host._smaps_from_measured_input.return_value = data["maps"]
            host.generate_and_process_mask.side_effect = lambda _d=data, **k: _d["mask"]
            host._sample_multistep_chunked.side_effect = lambda *a, _d=data, **k: fx.interleaved(
                _d["mu"]
            )
            batch = {"contrast": list(fx.CONTRASTS), "subject_id": group(s, b)}
            _generate(host, data, batch)
            assert isinstance(host._calibration_rung, CalibrationRung)
            _score(host, data, ("psnr",), unwhitener)
            host._calibration_rung = None
    return host, Path(DiffusionTrainingStrategy.finish_residual_calibration(host))


def test_the_pass_writes_an_artifact_the_provider_loads_and_draws_from(tmp_path: Path) -> None:
    host, path = _calibrate(tmp_path)
    assert path == calibration_path(host.residual_checkpoint) and path.is_file()
    artifact = json.loads(path.read_text())
    assert artifact["grouping_unit"] == "subject"
    assert artifact["jackknife_groups"] == SUBJECTS
    assert artifact["calibration_index_path"] == "calibration.json"
    opened = {k: v for k, v in artifact["kappa"].items() if v > 0}
    assert opened, artifact["closed_reason"]
    # The error was drawn at kappa = 1; closed neighbours' leakage lifts the delivered kappa a
    # little (A3), a U off the scoring frame by the loader scale (3) would move it ninefold.
    assert all(0.5 < v < 4.0 for v in opened.values()), opened
    assert set(artifact["closed_reason"]) == set(artifact["kappa"]) - set(opened)
    # The reader: the seam loads it under the same key and draws a non-zero residual.
    seam = ResidualEnsembleSeam(fx.config(), host.residual_checkpoint, host._calibration_pass.key)
    rung = fx.draw(seam, fx.batch(seed=999))
    assert rung.free.any() and rung.std.abs().max() > 0


def test_jackknife_groups_are_subjects_not_batches(tmp_path: Path) -> None:
    """PLANTED: a group per batch would count 32 groups and understate the SE."""
    _, path = _calibrate(tmp_path, group=lambda s, b: [f"sub-{s:02d}"] * 2)
    assert json.loads(path.read_text())["jackknife_groups"] == SUBJECTS
    _, per_batch = _calibrate(tmp_path / "b", group=lambda s, b: [f"sub-{s:02d}-{b}"] * 2)
    assert json.loads(per_batch.read_text())["jackknife_groups"] == SUBJECTS * BATCHES


def test_the_pass_needs_the_subject_ids(tmp_path: Path) -> None:
    data = fx.batch()
    host = _host(tmp_path, data, mode="none", calibrate=True)
    with pytest.raises(ValueError, match="subject_id"):
        _generate(host, data, {"contrast": list(fx.CONTRASTS)})


def test_rows_of_an_uncalibrated_contrast_are_dropped(tmp_path: Path) -> None:
    """FLAIR rows carry no calibration key; they are dropped before the sums, not keyed."""
    cfg = fx.config()
    checkpoint, key = fx.artifact(tmp_path, cfg)
    calibration = ResidualCalibrationPass(key, checkpoint, "cal.json")
    data = fx.batch()
    rung = calibration.support(
        measurement=data["full"] * data["mask"],
        mask=data["mask"],
        full_kspace=data["full"],
        smaps=data["maps"],
        noise_sigma=data["sigma"],
        line_dim=-1,
        contrast=["FLAIR", "T2"],
        group=["sub-01", "sub-01"],
        accel=fx.ACCEL,
    )
    calibration.add(
        rung,
        mu=data["mu"],
        heldout={k: data[k] for k in ("heldout_a", "heldout_b")},
        to_scoring_basis=lambda t, rows: t,
        noise_factor=fx.SIGMA * torch.eye(fx.COILS, dtype=torch.complex64).expand(fx.BATCH, -1, -1),
    )
    assert calibration.rows == 1
    assert all("/T2/" in k for k in calibration.total["sub-01"] if not k.startswith("sigma"))


def test_finish_on_a_pass_that_is_not_a_calibration_is_a_no_op(tmp_path: Path) -> None:
    host = _host(tmp_path, fx.batch())
    assert DiffusionTrainingStrategy.finish_residual_calibration(host) is None
