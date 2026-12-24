"""The B-1.7 Dice-risk (RCPS) certificate payload over a calibration cohort."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.core.metrics.quantitative.segmentation import dice_score, get_segmenter
from spectramr.infrastructure.calibration.cohort import (
    batch_to_device,
    subject_ids,
    unpack_calibration_pair,
)
from spectramr.infrastructure.calibration.dice_risk_certificate import DiceRiskCertificate


def dice_risk_payload(
    model: torch.nn.Module,
    batches: list[Any],
    *,
    alpha: float,
    delta: float,
    segmenter_backend: str,
    n_classes: int,
    independence_unit: str,
    device: torch.device | str,
    checkpoint_path: str,
) -> dict[str, Any]:
    """Segment prediction and target per batch and certify a Hoeffding bound on the expected 1 - Dice.

    One Hoeffding draw per independent unit (#1707): per-subject mean risk when
    ``independence_unit == 'subject'``. Host-side once per run; one forward per batch under no_grad.
    """
    segmenter = get_segmenter(segmenter_backend, n_classes=n_classes)
    risks: list[float] = []
    per_unit: dict[str, list[float]] = {}
    was_training = getattr(model, "training", False)
    if hasattr(model, "eval"):
        model.eval()
    with torch.no_grad():
        for batch in batches:
            batch = batch_to_device(batch, device)
            pred, target = unpack_calibration_pair(batch, model)
            d = dice_score(segmenter.segment(pred), segmenter.segment(target), segmenter.n_classes)
            batch_risks = (1.0 - d).reshape(-1).tolist()
            risks.extend(batch_risks)
            if independence_unit == "subject":
                for sid, risk in zip(
                    subject_ids(batch, len(batch_risks)), batch_risks, strict=True
                ):
                    per_unit.setdefault(sid, []).append(risk)
    if was_training and hasattr(model, "train"):
        model.train()
    draws = (
        [sum(v) / len(v) for v in per_unit.values()] if independence_unit == "subject" else risks
    )
    n = len(draws)
    mean_risk = (sum(draws) / n) if n else 1.0
    report = DiceRiskCertificate(alpha=alpha, delta=delta).certify(
        mean_risk, max(n, 1), independence_unit=independence_unit, n_samples_scored=len(risks)
    )
    payload = report.to_dict()
    payload["checkpoint_path"] = str(checkpoint_path)
    payload["segmenter_backend"] = segmenter_backend
    return payload
