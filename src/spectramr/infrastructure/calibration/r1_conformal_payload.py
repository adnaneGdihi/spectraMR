"""The R1 (CDFC) conformal certificate payload over a subject-split calibration cohort."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from spectramr.infrastructure.calibration.cohort import (
    calibration_input_target,
    cap_images,
    count_images,
    unpack_calibration_pair,
)
from spectramr.infrastructure.calibration.conformal import ConformalCalibrator
from spectramr.infrastructure.calibration.runner import ConformalCalibrationRunner
from spectramr.infrastructure.calibration.score_registry import resolve_calibration_score


def r1_conformal_payload(
    model: torch.nn.Module,
    calib_all: list[Any],
    test_all: list[Any],
    split_info: dict[str, Any],
    *,
    score_fn: str,
    alpha: float,
    foreground_threshold: float | None,
    n_calibration: int,
    marker_basis_path: str | None,
    device: torch.device | str,
    checkpoint_path: str | None,
    maps_dir: Path | None = None,
) -> dict[str, Any]:
    """Fit the split-conformal quantile on ``calib_all`` and measure coverage on ``test_all``.

    Host-side once per run; one model forward per calibration and test batch under no_grad.
    ``checkpoint_path`` is stamped when the caller knows it.
    """
    raw_score = resolve_calibration_score(score_fn)
    score_kwargs: dict[str, Any] = {}
    if marker_basis_path is not None:
        score_kwargs["marker_basis_path"] = marker_basis_path

    def _bound_score(pred, target, _fn=raw_score, _kw=score_kwargs):
        return _fn(pred, target, **_kw)

    calibrator = ConformalCalibrator(
        score_fn=_bound_score, alpha=alpha, foreground_threshold=foreground_threshold
    )
    runner = ConformalCalibrationRunner(
        model=model,
        calibrator=calibrator,
        device=device,
        unpack_batch=calibration_input_target,
        predict_pair=lambda batch, _m=model: unpack_calibration_pair(batch, _m),
        maps=maps_dir is not None,
    )
    calib_batches, n_calib_images = cap_images(calib_all, n_calibration)
    report = runner.run(calib_batches, test_all)
    payload = {
        "quantile": report.quantile,
        "alpha": report.alpha,
        "empirical_coverage": report.empirical_coverage,
        "avg_set_size": report.avg_set_size,
        "score_fn": score_fn,
        "foreground_threshold": foreground_threshold,
        "n_calibration_requested": n_calibration,
        "n_calibration_images": n_calib_images,
        "n_calibration_pixels": report.n_calibration,
        "n_test_images": count_images(test_all),
        **split_info,
    }
    if checkpoint_path is not None:
        payload["checkpoint_path"] = checkpoint_path
    if report.maps is not None:
        from spectramr.infrastructure.reporting.plotters.conformal_maps import frame_from_maps

        # The report pipeline reads report_artifacts/<fig_id>.csv as that figure's frame.
        maps_dir.mkdir(parents=True, exist_ok=True)
        path = maps_dir / "fig_conformal_maps.csv"
        frame_from_maps(report.maps).to_csv(path, index=False)
        payload["conformal_maps"] = str(path)
    return payload
