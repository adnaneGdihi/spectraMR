"""PR-CC science: split-conformal calibration of the physics-residual certificate.

Pure of any training environment, so it is testable on tiny tensors; the
``phys_residual_conformal`` checkpoint operation wires config and the frozen estimator
into :func:`run_phys_residual_calibration`.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any

import torch

from spectramr.data.batch_types import read_batch_field
from spectramr.data.precision import require_device_lift_route
from spectramr.infrastructure.calibration.phys_residual_certificate import (
    PhysResidualConformalCertificate,
)

_INPUT_KEYS = ("input",)


def _extract_input_target_b0(
    batch: Any, default_b0: float
) -> tuple[torch.Tensor, torch.Tensor, float, tuple[str, ...]]:
    """Extract ``(model_input, observed_image, b0, subject_ids)`` from a batch.

    Accepts a dict (``input``/``image``/``kspace``/``y`` + ``target`` + optional
    ``field_strength``) or a 2-tuple ``(input, target)``. Raises otherwise (no
    silent fallback).
    """
    if isinstance(batch, (tuple, list)) or not hasattr(batch, "get"):
        raise ValueError(
            f"PR-CC cannot extract (input, target, b0, subject_id) from a batch of type "
            f"{type(batch).__name__}; it splits calibration from test by subject."
        )
    x = read_batch_field(batch, *_INPUT_KEYS)
    y = read_batch_field(batch, "target")
    if x is None or y is None:
        raise ValueError(f"PR-CC batch needs an input key {_INPUT_KEYS} and 'target'.")
    b0 = read_batch_field(batch, "field_strength", default=default_b0)
    subjects = read_batch_field(batch, "subject_id")
    if subjects is None:
        raise ValueError(
            "PR-CC splits calibration from test by subject; the batch carries no 'subject_id'. "
            "The calibration manifest must list a subject_id per sample."
        )
    subjects = (subjects,) if isinstance(subjects, str) else tuple(str(v) for v in subjects)
    if isinstance(b0, torch.Tensor):
        flat = b0.flatten()
        if flat.numel() > 1 and not bool((flat == flat[0]).all()):
            raise ValueError(
                f"PR-CC batch mixes field strengths {sorted(set(flat.tolist()))}; "
                "the calibration unit is one field."
            )
        b0 = float(flat[0].item())
    return x, y, float(b0), subjects


def run_phys_residual_calibration(
    param_map_fn: Callable[[torch.Tensor], torch.Tensor],
    dataloader: Any,
    *,
    alpha: float,
    acquisition: dict[str, float],
    contrast_type: str,
    stratify_by: str,
    calibration_fraction: float,
    device: Any = "cpu",
    default_b0: float = 0.3,
) -> dict[str, Any]:
    """Run the PR-CC split-conformal calibration over a dataloader.

    Args:
        param_map_fn: Frozen estimator ``x -> (rho, T1, T2)`` map ``[B, 3, H, W]``.
        dataloader: Iterable of batches (dict or 2-tuple).
        alpha: Mis-coverage rate.
        acquisition: ``{"TR","TE","TI"}`` (ms).
        contrast_type: Contrast routed to the Bloch forward.
        stratify_by: ``"none"`` (marginal) or ``"b0"`` (Mondrian per-field).
        calibration_fraction: Fraction used as the calibration split.
        device: Compute device.
        default_b0: Field strength when a batch carries none.

    Returns:
        The certificate report dict.

    Raises:
        ValueError: empty loader.
    """
    require_device_lift_route("physics-residual conformal calibration")
    units: list[tuple[torch.Tensor, torch.Tensor, float, tuple[str, ...]]] = []
    with torch.no_grad():
        for batch in dataloader:
            x, y, b0, subjects = _extract_input_target_b0(batch, default_b0)
            x = x.to(device)
            y = y.to(device)
            params = param_map_fn(x).detach()
            units.append((params, y, b0, subjects))
    if not units:
        raise ValueError("PR-CC calibration loader is empty.")

    mondrian = stratify_by == "b0"
    groups: dict[float | None, list] = defaultdict(list)
    for u in units:
        groups[u[2] if mondrian else None].append(u)
    calib_units, test_units, n_mixed = [], [], 0
    for group in groups.values():
        subjects = sorted({sid for u in group for sid in u[3]})
        k = max(1, int(len(subjects) * calibration_fraction))
        calib_subjects = set(subjects[:k])
        for u in group:
            in_calib = [sid in calib_subjects for sid in u[3]]
            if all(in_calib):
                calib_units.append(u)
            elif not any(in_calib):
                test_units.append(u)
            else:
                n_mixed += 1  # a batch straddling the split would leak a subject
    if not test_units:
        raise ValueError(
            "PR-CC has no test subjects left after the subject split; lower "
            "calibration_fraction or provide more subjects."
        )

    cert = PhysResidualConformalCertificate(
        alpha=alpha,
        acquisition=acquisition,
        contrast_type=contrast_type,
        stratify_by="b0" if mondrian else None,
    )
    cert.calibrate([(p, t, b0) for p, t, b0, _ in calib_units])

    eval_units = test_units
    coverages: list[float] = []
    flagged: list[float] = []
    for p, t, b0, _ in eval_units:
        try:
            res = cert.certify(p, t, b0=b0)
        except KeyError:
            continue  # unseen field under Mondrian
        coverages.append(res.coverage)
        flagged.append(float(res.flagged.float().mean().item()))

    coverage = sum(coverages) / len(coverages) if coverages else float("nan")
    flagged_fraction = sum(flagged) / len(flagged) if flagged else float("nan")

    report: dict[str, Any] = {
        "score_fn": "physics_residual",
        "alpha": float(alpha),
        "n_calibration": len(calib_units),
        "n_test": len(test_units),
        "n_dropped_mixed_subject": n_mixed,
        "stratify_by": stratify_by,
        "contrast_type": contrast_type,
        "acquisition": dict(acquisition),
        "coverage_at_alpha": coverage,
        "empirical_coverage": coverage,
        "flagged_fraction": flagged_fraction,
    }
    if mondrian:
        fields = sorted({u[2] for u in calib_units})
        per_field = {str(v): cert.quantile(b0=v) for v in fields}
        report["per_field_quantile"] = per_field
        finite = [q for q in per_field.values() if q != float("inf")]
        report["quantile"] = min(finite) if finite else float("inf")
    else:
        report["per_field_quantile"] = {}
        report["quantile"] = cert.quantile()
    return report


__all__ = ["run_phys_residual_calibration"]
