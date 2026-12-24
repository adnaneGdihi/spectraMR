"""SPEC-LIFECYCLE-001 U2/U4: ConformalOODGate."""

import pytest
import torch
from scipy.stats import binomtest

import spectramr.infrastructure.calibration as calibration_pkg
from spectramr.config.schemas.ood_gate import OODGroupingConfig
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.calibration.ood_gate import (
    ConformalOODGate,
    label_groups,
)

_G = OODGroupingConfig(by="field_strength", bins={"low": (0.0, 1.0), "high": (1.0, 4.0)})
_MONDRIAN = OODGroupingConfig(by="field_strength", bins={"t15": (1.4, 1.6), "t3": (2.9, 3.1)})
_POOL = OODGroupingConfig(
    by="field_strength", bins={"low": (0.0, 1.0), "high": (1.0, 4.0)}, small_group="pool"
)


def test_the_calibration_package_exports_the_gate():
    assert calibration_pkg.ConformalOODGate is ConformalOODGate
    assert calibration_pkg.label_groups is label_groups


def test_fit_refuses_a_group_below_the_size_floor():
    # alpha=0.1: floor = ceil(10) - 1 = 9; the "high" group has 8 scores
    scores = torch.cat([torch.rand(20), torch.rand(8)])
    groups = ["low"] * 20 + ["high"] * 8
    with pytest.raises(ValueError, match="high"):
        ConformalOODGate(0.1, _G).fit(scores, groups)


def test_small_group_pool_scores_against_the_marginal_set_and_stamps_pooled():
    scores = torch.cat([torch.rand(20), torch.rand(8)])
    groups = ["low"] * 20 + ["high"] * 8
    section = ConformalOODGate(0.1, _POOL).fit(scores, groups).to_manifest()
    assert section["groups"]["high"]["pooled"] is True
    assert section["groups"]["low"]["pooled"] is False


def test_degenerate_scores_raise_and_point_to_null_energy():
    scores = torch.full((30,), 1e-9)
    with pytest.raises(ValueError, match="null_energy"):
        ConformalOODGate(0.1, None).fit(scores, None)


def test_a_field_strength_in_no_bin_raises_at_fit():
    with pytest.raises(ValueError, match=r"7\.0"):
        label_groups(_G, [0.5, 3.0, 7.0])


def test_half_open_bins_put_the_upper_edge_in_the_next_bin():
    assert label_groups(_G, [0.0, 0.99, 1.0, 3.99]) == ["low", "low", "high", "high"]


def test_unseen_group_reject_never_falls_back_to_the_pooled_set():
    gate = ConformalOODGate(0.1, _G).fit(torch.arange(40.0), ["low"] * 20 + ["high"] * 20)
    d = gate.decide("v1", 0.0, 9.0)  # score 0 would pass every calibration set
    assert d.verdict == "unseen_group" and d.group is None and d.action != "model"


def test_unseen_group_raise_raises_at_predict():
    grouping = OODGroupingConfig(
        by="field_strength", bins={"low": (0.0, 1.0)}, unseen_group="raise"
    )
    gate = ConformalOODGate(0.1, grouping).fit(torch.arange(20.0), ["low"] * 20)
    with pytest.raises(ValueError, match="unseen"):
        gate.decide("v1", 0.0, 9.0)


def test_ties_are_conservative_and_stamped_ge():
    gate = ConformalOODGate(0.1, None).fit(torch.full((9,), 0.5), None)
    assert gate.decide("v1", 0.5, None).p_value == pytest.approx(1.0)  # (1 + 9) / 10
    assert gate.to_manifest()["tie_rule"] == "ge"


def test_table_sha256_mismatch_refuses_at_load():
    gate = ConformalOODGate(0.1, None).fit(torch.arange(1.0, 21.0), None)
    section = gate.to_manifest()
    tampered = {"scores/__marginal__": torch.arange(2.0, 22.0, dtype=torch.float64)}
    with pytest.raises(ConfigurationError, match="table_sha256"):
        ConformalOODGate.from_manifest(section, tampered)


def test_manifest_round_trip_reproduces_decisions():
    gate = ConformalOODGate(0.1, None).fit(torch.arange(1.0, 21.0), None)
    ops = {"scores/__marginal__": torch.arange(1.0, 21.0, dtype=torch.float64)}
    again = ConformalOODGate.from_manifest(gate.to_manifest(), ops)
    assert again.decide("v", 25.0, None) == gate.decide("v", 25.0, None)


# --- statistics: exact binomial interval, fixed seed, CPU -------------------------------------
def _ci_contains(hits: int, total: int, alpha: float = 0.1) -> bool:
    ci = binomtest(hits, total).proportion_ci(confidence_level=0.999, method="exact")
    return ci.low <= alpha <= ci.high


def test_false_alarm_rate_on_exchangeable_scores_is_within_the_binomial_interval():
    g = torch.Generator().manual_seed(0)
    reps, n = 2000, 99
    hits = 0
    for _ in range(reps):
        draw = torch.rand(n + 1, generator=g, dtype=torch.float64) + 1.0
        gate = ConformalOODGate(0.1, None).fit(draw[:n], None)
        hits += gate.decide("v", float(draw[n]), None).verdict == "reject"
    assert _ci_contains(hits, reps)


def test_mondrian_coverage_holds_per_group_and_the_pooled_gate_misses_a_group():
    g = torch.Generator().manual_seed(1)
    reps, n = 1500, 99
    scale = torch.tensor([1.0, 3.0], dtype=torch.float64)  # 1.5 T and 3 T scores differ in spread
    grouped = [0, 0]
    pooled = [0, 0]
    names = ["t15", "t3"]
    for _ in range(reps):
        cal = torch.randn(2, n + 1, generator=g, dtype=torch.float64).abs() * scale[:, None]
        fit_scores, test = cal[:, :n].reshape(-1), cal[:, n]
        labels = ["t15"] * n + ["t3"] * n
        gate = ConformalOODGate(0.1, _MONDRIAN).fit(fit_scores, labels)
        marginal = ConformalOODGate(0.1, None).fit(fit_scores, None)
        fs = torch.tensor([1.5, 3.0], dtype=torch.float64)
        for i, d in enumerate(gate.decide_batch(names, test, fs)):
            grouped[i] += d.verdict == "reject"
        for i, d in enumerate(marginal.decide_batch(names, test, None)):
            pooled[i] += d.verdict == "reject"
    assert all(_ci_contains(h, reps) for h in grouped)
    assert not all(_ci_contains(h, reps) for h in pooled)


def test_decide_batch_equals_decide_one_by_one():
    gate = ConformalOODGate(0.1, _G).fit(torch.arange(40.0), ["low"] * 20 + ["high"] * 20)
    scores, fs = torch.tensor([3.0, 30.0, 39.5, 100.0]), torch.tensor([0.5, 3.0, 0.9, 2.0])
    batch = gate.decide_batch(list("abcd"), scores, fs)
    assert batch == [
        gate.decide(c, float(s), float(f)) for c, s, f in zip("abcd", scores, fs, strict=True)
    ]
    assert [d.group for d in batch] == ["low", "high", "low", "high"]


def test_the_gate_scores_on_the_device_of_its_tables_with_no_python_loop_over_samples():
    gate = ConformalOODGate(0.1, None).fit(torch.arange(1.0, 21.0), None)
    _, p, _ = gate.p_values(torch.tensor([0.0, 10.5, 99.0]), None)
    assert p.tolist() == pytest.approx([1.0, 11 / 21, 1 / 21])


def test_non_finite_calibration_scores_raise():
    with pytest.raises(ValueError, match="NaN"):
        ConformalOODGate(0.1, None).fit(torch.tensor([1.0, float("nan")] * 10), None)


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, True])
def test_alpha_outside_the_open_unit_interval_raises(alpha):
    with pytest.raises(ValueError, match="alpha"):
        ConformalOODGate(alpha, None)


def test_pooled_manifest_round_trip_scores_the_small_group_against_the_marginal_set():
    scores = torch.arange(1.0, 29.0)
    gate = ConformalOODGate(0.1, _POOL).fit(scores, ["low"] * 20 + ["high"] * 8)
    again = ConformalOODGate.from_manifest(gate.to_manifest(), gate.ops_tensors())
    assert again.decide("v", 30.0, 3.0) == gate.decide("v", 30.0, 3.0)
    assert gate.decide("v", 30.0, 3.0).n_group == 28


def test_a_manifest_with_an_unknown_tie_rule_refuses():
    gate = ConformalOODGate(0.1, None).fit(torch.arange(1.0, 21.0), None)
    with pytest.raises(ConfigurationError, match="tie_rule"):
        ConformalOODGate.from_manifest({**gate.to_manifest(), "tie_rule": "gt"}, gate.ops_tensors())
