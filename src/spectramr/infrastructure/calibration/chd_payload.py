"""The R2 (CHD) certificate payload over a subject-split calibration cohort."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.infrastructure.calibration.chd import CalibratedHallucinationDetector
from spectramr.infrastructure.calibration.cohort import (
    cap_images,
    count_images,
    foreground_scores,
)


def chd_payload(
    model: torch.nn.Module,
    calib_all: list[Any],
    test_all: list[Any],
    split_info: dict[str, Any],
    *,
    beta: float,
    delta: float,
    n_calibration: int,
    foreground_threshold: float | None,
    device: torch.device | str,
    checkpoint_path: str | None,
) -> dict[str, Any]:
    """Fit the hallucination threshold on calibration pixels (H=0) and measure the FPR on the test half.

    Host-side once per run; one model forward per calibration and test batch under no_grad.
    """
    calib_batches, n_calib_images = cap_images(calib_all, n_calibration)
    cal_scores = foreground_scores(calib_batches, model, foreground_threshold, device)
    test_scores = foreground_scores(test_all, model, foreground_threshold, device)
    detector = CalibratedHallucinationDetector(beta=beta, delta=delta).fit(cal_scores)
    return {
        "beta": beta,
        "delta": delta,
        "threshold": detector.threshold,
        "fpr_upper_bound": detector.fpr_upper_bound,
        "dkw_slack": detector.fpr_upper_bound - beta,
        "bound_is_tight": detector.bound_is_tight,
        "empirical_fpr": detector.empirical_fpr(test_scores),
        "score_fn": "absolute_residual",
        "foreground_threshold": foreground_threshold,
        "n_calibration_requested": n_calibration,
        "n_calibration_images": n_calib_images,
        "n_calibration_pixels": detector.n_calibration,
        "n_test_images": count_images(test_all),
        "checkpoint_path": checkpoint_path,
        **split_info,
    }
