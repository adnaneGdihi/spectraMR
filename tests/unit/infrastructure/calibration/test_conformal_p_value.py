"""U2 conformal p-value and the G10 false-alarm acceptance test."""

import math

import pytest
import torch
from scipy import stats

import spectramr.infrastructure.calibration as calibration_pkg
from spectramr.infrastructure.calibration.conformal import conformal_p_value

ALPHA, N, R, SEED = 0.1, 99, 4000, 0


def _ref_p(cal: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return (1 + (cal[None, :] >= s[:, None]).sum(1)).double() / (len(cal) + 1)


def test_the_calibration_package_exports_the_p_value():
    assert calibration_pkg.conformal_p_value is conformal_p_value


# --- the p-value ------------------------------------------
def test_p_value_formula_and_conservative_ties():
    cal = torch.tensor([1.0, 2.0, 2.0, 3.0])
    s = torch.tensor([0.0, 2.0, 3.0, 4.0])
    # #{cal >= s}: 4, 3, 1, 0  ->  (1 + count) / 5
    assert conformal_p_value(cal, s).tolist() == pytest.approx([1.0, 0.8, 0.4, 0.2])


def test_strict_greater_than_is_wrong_on_rounded_scores():
    cal = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    s = torch.tensor([0.5])
    wrong = (1 + (cal > s).sum()) / (len(cal) + 1)  # 0.1: would reject at alpha=0.1
    assert wrong.item() == pytest.approx(0.1)
    assert conformal_p_value(cal, s).item() == pytest.approx(1.0)


def test_denominator_is_n_plus_one_not_n():
    cal = torch.arange(1.0, 10.0)
    p = conformal_p_value(cal, torch.tensor([100.0]))
    assert p.item() == pytest.approx(1 / 10)
    assert p.item() != pytest.approx(1 / 9)


def test_minimum_p_is_one_over_n_plus_one_so_small_groups_never_reject():
    n_small = math.ceil(1 / ALPHA) - 2  # 8
    p_small = conformal_p_value(torch.arange(float(n_small)), torch.tensor([1e9]))
    assert p_small.item() == pytest.approx(1 / (n_small + 1))
    assert p_small.item() > ALPHA
    p_ok = conformal_p_value(torch.arange(float(n_small + 1)), torch.tensor([1e9]))
    assert p_ok.item() <= ALPHA


# --- G10 ---------------------------------------------------------------------------------------
def _rejection_rate(p_fn, *, redraw: bool = True) -> tuple[int, int]:
    g = torch.Generator().manual_seed(SEED)
    scores = torch.randn(R, N + 1, generator=g, dtype=torch.float64)
    hits = 0
    for r in range(R):
        cal = scores[r if redraw else 0, :N].sort().values
        hits += int(p_fn(cal, scores[r, N:]).item() <= ALPHA)
    return hits, R


def _contains_alpha(hits: int, total: int) -> bool:
    ci = stats.binomtest(hits, total).proportion_ci(confidence_level=0.999, method="exact")
    return ci.low <= ALPHA <= ci.high


def test_g10_false_alarm_rate_interval_contains_alpha():
    assert _contains_alpha(*_rejection_rate(conformal_p_value))


def test_g10_harness_accepts_the_reference_and_rejects_a_fixed_calibration_set():
    assert _contains_alpha(*_rejection_rate(_ref_p))
    # the naive test: one calibration set, many test points -> the rate is a Beta draw, not alpha
    assert not _contains_alpha(*_rejection_rate(_ref_p, redraw=False))


def test_fixed_calibration_set_false_alarm_rate_is_beta_not_binomial():
    k = math.floor(ALPHA * (N + 1))
    g = torch.Generator().manual_seed(SEED)
    cal = torch.randn(2000, N, generator=g, dtype=torch.float64).sort(dim=1).values
    # reject iff s > the k-th largest calibration score; its exceedance probability is 1 - Phi(c)
    rate = stats.norm.sf(cal[:, N - k].numpy())
    assert rate.mean() == pytest.approx(ALPHA, abs=4 * rate.std() / math.sqrt(len(rate)))
    assert stats.kstest(rate, stats.beta(k, N + 1 - k).cdf).pvalue > 1e-3
    # a Binomial(m, alpha) model would put the spread at sqrt(alpha(1-alpha)/m): far smaller for large m
    assert rate.std() > 5 * math.sqrt(ALPHA * (1 - ALPHA) / 4000)
