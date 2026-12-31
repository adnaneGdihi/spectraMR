r"""The change a patient's measurement can show, from the disagreement inside one visit.

A visit measures a quantity in several acquisition planes :math:`o`,

.. math::  m_{ivo}=V_i+b_o+c_v+r_{iv}+e_{ivo},\qquad
           \mathrm{sd}(D_i)=\sqrt{2\,(\sigma_r^2+\hat\sigma_{e,i}^2/O)},

with plane bias :math:`b_o`, scanner bias :math:`c_v`, a visit effect :math:`r` shared by the planes
and plane noise :math:`e`. The spread over planes estimates :math:`\sigma_{e,i}`; :math:`r` cannot
be seen in one visit and comes from subjects scanned twice. :math:`\hat\sigma_{e,i}^2` has only
:math:`O-1` degrees of freedom, so it is shrunk to the pooled value by the share of its variance
that sampling does not explain.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from spectramr.core.metrics.anchor_conformal import conformal_quantile

__all__ = ["OneVisitNull", "evaluate_one_visit_null", "fit_one_visit_null"]


def _spread(visits: np.ndarray, plane_bias: np.ndarray) -> np.ndarray:
    """Unbiased variance over planes of each visit, ``visits`` being ``[..., O]``."""
    centred = visits - plane_bias
    return centred.var(axis=-1, ddof=1)


def _difference(values: np.ndarray) -> np.ndarray:
    """Second visit minus first, each the mean over its planes."""
    return values[:, 1].mean(axis=-1) - values[:, 0].mean(axis=-1)


@dataclass(frozen=True)
class OneVisitNull:
    """Variance components of a repeat-scanned group; :meth:`sd` predicts for a new visit."""

    plane_bias: np.ndarray
    scanner_shift: float
    visit_variance: float
    plane_variance: float
    individual_weight: float

    def sd(self, visit: np.ndarray, *, individual: bool = True) -> np.ndarray:
        """Predicted standard deviation of the no-change difference from ``[..., O]`` planes."""
        weight = self.individual_weight if individual else 0.0
        own = _spread(np.asarray(visit, dtype=float), self.plane_bias)
        variance = weight * own + (1 - weight) * self.plane_variance
        return np.sqrt(2 * (self.visit_variance + variance / len(self.plane_bias)))


def fit_one_visit_null(values: np.ndarray) -> OneVisitNull:
    """Fit from ``[subjects, 2 visits, O planes]`` of subjects who did not change."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 3 or values.shape[1] != 2 or values.shape[2] < 2 or len(values) < 3:
        raise ValueError(f"expected [n >= 3, 2, O >= 2] values, got {values.shape}.")
    if not np.isfinite(values).all():
        raise ValueError("every subject needs every plane at both visits; got missing values.")
    planes = values.shape[2]
    plane_bias = (values - values.mean(axis=2, keepdims=True)).mean(axis=(0, 1))
    spread = _spread(values, plane_bias)
    pooled = float(spread.mean())
    difference = _difference(values)
    visit = max(float(difference.var(ddof=1)) / 2 - pooled / planes, 0.0)
    sampling = 2 / (planes + 1) * float((spread**2).mean())
    total = float(spread.var(ddof=1))
    weight = max(1 - sampling / total, 0.0) if total > 0 else 0.0
    return OneVisitNull(plane_bias, float(difference.mean()), visit, pooled, weight)


def _radius(scores: np.ndarray, alpha: float) -> float:
    return float(conformal_quantile(torch.as_tensor(scores, dtype=torch.float64), alpha))


def evaluate_one_visit_null(values: np.ndarray, *, alpha: float = 0.1) -> dict[str, float]:
    """Leave-one-subject-out test of the prediction from visit 1 against a single group width.

    Each held-out difference is compared with a conformal interval calibrated on the others. The
    components are fitted on those same subjects, so coverage is approximate, not guaranteed.
    """
    values = np.asarray(values, dtype=float)
    n, difference = len(values), _difference(values)
    hits, widths = np.zeros((2, n)), np.zeros((2, n))
    predicted = np.zeros(n)
    for i in range(n):
        rest = np.delete(values, i, axis=0)
        null = fit_one_visit_null(rest)
        errors = np.abs(difference - null.scanner_shift)
        for k, individual in enumerate((True, False)):
            scale = null.sd(values[i, 0], individual=individual)
            widths[k, i] = scale * _radius(
                np.delete(errors, i) / null.sd(rest[:, 0], individual=individual), alpha
            )
            hits[k, i] = errors[i] <= widths[k, i]
        predicted[i] = _spread(values[i, 0], null.plane_bias) ** 0.5
    null = fit_one_visit_null(values)
    actual = np.abs(difference - null.scanner_shift)
    ranks = np.stack([np.argsort(np.argsort(v)) for v in (predicted, actual)])
    return {
        "subjects": float(n),
        "scanner_shift": null.scanner_shift,
        "visit_sd": null.visit_variance**0.5,
        "plane_sd": null.plane_variance**0.5,
        "individual_weight": null.individual_weight,
        "spearman": float(np.corrcoef(ranks)[0, 1]),
        "coverage_individual": float(hits[0].mean()),
        "coverage_group": float(hits[1].mean()),
        "width_individual": float(widths[0].mean()),
        "width_group": float(widths[1].mean()),
    }
