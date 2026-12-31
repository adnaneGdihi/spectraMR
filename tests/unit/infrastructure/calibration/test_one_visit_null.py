"""The one-visit null recovers simulated variance components and helps only when they differ."""

from __future__ import annotations

import numpy as np
import pytest

from spectramr.infrastructure.calibration.one_visit_null import (
    evaluate_one_visit_null,
    fit_one_visit_null,
)


def _simulate(n: int, *, sigma_r: float, sigma_e: np.ndarray, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    truth = rng.normal(30, 10, (n, 1, 1)) + np.array([0.0, 1.0, -2.0])
    visit = rng.normal(0, sigma_r, (n, 2, 1)) + np.array([0.0, 0.7])[None, :, None]
    return truth + visit + sigma_e[:, None, None] * rng.normal(size=(n, 2, 3))


def test_components_are_recovered() -> None:
    null = fit_one_visit_null(_simulate(6000, sigma_r=0.5, sigma_e=np.full(6000, 1.2)))
    assert null.visit_variance == pytest.approx(0.25, abs=0.04)
    assert null.plane_variance == pytest.approx(1.44, rel=0.05)
    assert null.scanner_shift == pytest.approx(0.7, abs=0.05)
    assert null.individual_weight < 0.1  # every subject has the same noise
    assert null.plane_bias == pytest.approx([1 / 3, 4 / 3, -5 / 3], abs=0.05)


def test_subjects_that_differ_get_their_own_width() -> None:
    sigma = np.where(np.arange(300) % 2, 0.3, 3.0)
    report = evaluate_one_visit_null(_simulate(300, sigma_r=0.1, sigma_e=sigma))
    assert report["individual_weight"] > 0.2
    assert report["spearman"] > 0.3
    assert report["width_individual"] < report["width_group"]
    assert report["coverage_individual"] == pytest.approx(0.9, abs=0.05)


def test_the_group_width_covers() -> None:
    report = evaluate_one_visit_null(_simulate(200, sigma_r=1.0, sigma_e=np.full(200, 1.0)))
    assert report["coverage_group"] == pytest.approx(0.9, abs=0.05)


@pytest.mark.parametrize(
    "bad", [np.zeros((5, 3, 3)), np.zeros((2, 2, 3)), np.full((5, 2, 3), np.nan)]
)
def test_unusable_input_raises(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        fit_one_visit_null(bad)
