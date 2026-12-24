"""``guarded_ring_fidelity``: one planted violation per guard, the partial suffix, and loud refusals."""

from __future__ import annotations

import math

import pytest

from spectramr.config.schemas.enums import SelectionRule
from spectramr.config.schemas.validation import ValidationSelectionConfigSchema
from spectramr.infrastructure.training.strategies.selection_rules import (
    SNR_GUARD_MIN,
    apply_selection_rule,
    required_metrics,
)

CFG = ValidationSelectionConfigSchema(rule=SelectionRule.GUARDED_RING_FIDELITY)


def _clean() -> dict[str, float]:
    metrics = {
        "val_ring_nrmse_mid1_vs_zf_mean": 0.8,
        "val_ring_nrmse_mid2_vs_zf_mean": 0.6,
        "val_fabrication_excess_8x": 0.2,
        "val_nse_hall_8x": 0.8,
    }
    for ring in ("mid1", "mid2", "high"):
        metrics[f"val_ring_power_ratio_{ring}_8x"] = 0.9
        metrics[f"val_ring_target_snr_{ring}_8x"] = 10.0
    return metrics


def _run(metrics: dict[str, float], *, complete: bool = True) -> dict[str, float]:
    return apply_selection_rule(
        SelectionRule.GUARDED_RING_FIDELITY, metrics, CFG, complete=complete
    )


def test_clean_cascade_scores_the_mean_ring_error_and_does_not_trip() -> None:
    out = _run(_clean())
    assert out["val_guarded_ring_fidelity_mean"] == pytest.approx(0.7)
    assert out["val_selection_guard_tripped"] == 0.0


def test_fabrication_violation_trips_and_is_penalised() -> None:
    metrics = _clean() | {"val_fabrication_excess_8x": 0.5}
    out = _run(metrics)
    assert out["val_selection_guard_tripped"] == 1.0
    assert out["val_guarded_ring_fidelity_mean"] == pytest.approx(0.7 + CFG.penalty * 0.2)


def test_hallucination_violation_trips() -> None:
    out = _run(_clean() | {"val_nse_hall_8x": 0.95})
    assert out["val_selection_guard_tripped"] == 1.0


@pytest.mark.parametrize("key", ["val_fabrication_excess_8x", "val_nse_hall_8x"])
@pytest.mark.parametrize("planted", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("penalty", [10.0, 0.0])
def test_a_non_finite_guard_value_makes_the_candidate_unselectable(key, planted, penalty) -> None:
    """max(0.0, nan) is 0.0, which used to pass a NaN guard as perfect."""
    cfg = ValidationSelectionConfigSchema(rule=SelectionRule.GUARDED_RING_FIDELITY, penalty=penalty)
    out = apply_selection_rule(cfg.rule, _clean() | {key: planted}, cfg, complete=True)
    assert out["val_selection_guard_tripped"] == 1.0
    assert out["val_guarded_ring_fidelity_mean"] == math.inf
    assert out["val_selection_guard_excess_8x"] == math.inf


def test_power_violation_trips_only_on_a_well_measured_ring() -> None:
    loud = _clean() | {"val_ring_power_ratio_mid2_8x": 1.2}
    assert _run(loud)["val_selection_guard_tripped"] == 1.0
    weak = _clean() | {"val_ring_power_ratio_mid2_8x": 1.2, "val_ring_target_snr_mid2_8x": 2.0}
    assert _run(weak)["val_selection_guard_tripped"] == 0.0


def test_partial_cascade_uses_partial_inputs_and_names_the_partial_composite() -> None:
    metrics = _clean()
    for ring in ("mid1", "mid2"):
        metrics[f"val_ring_nrmse_{ring}_vs_zf_mean_partial"] = metrics.pop(
            f"val_ring_nrmse_{ring}_vs_zf_mean"
        )
    out = _run(metrics, complete=False)
    assert "val_guarded_ring_fidelity_mean_partial" in out
    assert "val_guarded_ring_fidelity_mean" not in out


def test_missing_ring_inputs_raise_instead_of_degrading() -> None:
    metrics = _clean()
    del metrics["val_ring_nrmse_mid1_vs_zf_mean"]
    del metrics["val_ring_nrmse_mid2_vs_zf_mean"]
    with pytest.raises(ValueError, match="ring_nrmse"):
        _run(metrics)


def test_missing_guard_input_raises() -> None:
    metrics = _clean()
    del metrics["val_fabrication_excess_8x"]
    with pytest.raises(ValueError, match="fabrication_excess"):
        _run(metrics)


def test_rule_none_emits_nothing_and_needs_no_inputs() -> None:
    assert apply_selection_rule(SelectionRule.NONE, {}, CFG, complete=True) == {}
    assert required_metrics("none") == ()


def test_unknown_rule_raises() -> None:
    with pytest.raises(ValueError):
        apply_selection_rule("best_guess", _clean(), CFG, complete=True)
    with pytest.raises(ValueError):
        required_metrics("best_guess")


def test_required_metrics_name_the_ring_and_guard_inputs() -> None:
    names = required_metrics(SelectionRule.GUARDED_RING_FIDELITY)
    assert {"ring_nrmse_mid2", "ring_power_ratio_high", "fabrication_excess", "nse_hall"} <= set(
        names
    )


def _fabricates_at_32() -> dict[str, float]:
    """Fine at 8x, fabricating at 32x -- the reverse_refine / support_ordered shape."""
    metrics = _clean()
    metrics["val_hfen_vs_zf_mean"] = 0.9
    metrics["val_fabrication_excess_32x"] = 0.5
    metrics["val_nse_hall_32x"] = 0.8
    for ring in ("mid1", "mid2", "high"):
        metrics[f"val_ring_power_ratio_{ring}_32x"] = 0.9
        metrics[f"val_ring_target_snr_{ring}_32x"] = 10.0
    return metrics


def test_default_guards_only_8x_and_reports_that_rung() -> None:
    out = _run(_fabricates_at_32())
    assert out["val_selection_guard_tripped"] == 0.0
    assert out["val_guarded_ring_fidelity_mean"] == pytest.approx(0.7)
    assert {k for k in out if k.startswith("val_selection_guard_excess")} == {"val_selection_guard_excess_8x"}


@pytest.mark.parametrize("rule", [SelectionRule.GUARDED_RING_FIDELITY, SelectionRule.GUARDED_HFEN_VS_ZF])
def test_planted_32x_fabrication_trips_only_when_32x_is_guarded(rule) -> None:
    """PLANTED: the 8x-only guard passes this arm; guarding 32x penalises it and names the rung."""
    cfg = ValidationSelectionConfigSchema(rule=rule, guard_accelerations=[8, 32])
    out = apply_selection_rule(rule, _fabricates_at_32(), cfg, complete=True)
    assert out["val_selection_guard_tripped"] == 1.0
    assert out["val_selection_guard_excess_8x"] == 0.0
    assert out["val_selection_guard_excess_32x"] == pytest.approx(0.2)
    composite = next(v for k, v in out.items() if k.startswith("val_guarded_"))
    base = 0.7 if rule is SelectionRule.GUARDED_RING_FIDELITY else 0.9
    assert composite == pytest.approx(base + cfg.penalty * 0.2)


def test_guarded_hfen_vs_zf_without_a_violation_is_the_cohort_selector() -> None:
    cfg = ValidationSelectionConfigSchema(rule=SelectionRule.GUARDED_HFEN_VS_ZF, guard_accelerations=[8, 32])
    metrics = _fabricates_at_32()
    metrics["val_fabrication_excess_32x"] = 0.1
    out = apply_selection_rule(SelectionRule.GUARDED_HFEN_VS_ZF, metrics, cfg, complete=True)
    assert out["val_guarded_hfen_vs_zf_mean"] == metrics["val_hfen_vs_zf_mean"]


def test_a_guarded_rung_the_cascade_did_not_stamp_raises() -> None:
    cfg = ValidationSelectionConfigSchema(rule=SelectionRule.GUARDED_RING_FIDELITY, guard_accelerations=[8, 32])
    with pytest.raises(ValueError, match="val_fabrication_excess_32x"):
        apply_selection_rule(SelectionRule.GUARDED_RING_FIDELITY, _clean(), cfg, complete=True)


def test_guarded_hfen_vs_zf_needs_its_selector() -> None:
    cfg = ValidationSelectionConfigSchema(rule=SelectionRule.GUARDED_HFEN_VS_ZF)
    with pytest.raises(ValueError, match="val_hfen_vs_zf_mean"):
        apply_selection_rule(SelectionRule.GUARDED_HFEN_VS_ZF, _clean(), cfg, complete=True)


def test_guard_accelerations_are_validated_as_a_ladder() -> None:
    assert ValidationSelectionConfigSchema(guard_accelerations=[32, 8, 8]).guard_accelerations == [8.0, 32.0]
    with pytest.raises(ValueError):
        ValidationSelectionConfigSchema(guard_accelerations=[])
    with pytest.raises(ValueError):
        ValidationSelectionConfigSchema(guard_accelerations=[0])


def test_guarded_hfen_requires_every_input_the_guard_reads() -> None:
    """PLANTED: the guard skips a rung whose ring inputs are absent, so the rule must require them."""
    names = set(required_metrics(SelectionRule.GUARDED_HFEN_VS_ZF))
    for ring in ("mid1", "mid2", "high"):
        assert {f"ring_power_ratio_{ring}", f"ring_target_snr_{ring}"} <= names
    assert {"hfen", "fabrication_excess", "nse_hall"} <= names


@pytest.mark.parametrize("planted", [float("nan"), float("inf")])
@pytest.mark.parametrize("field", ["power_ratio", "target_snr"])
def test_a_non_finite_ring_guard_fails_instead_of_passing(field, planted) -> None:
    """PLANTED: a NaN power ratio or SNR used to ``continue`` past the guard as if it passed."""
    out = _run(_clean() | {f"val_ring_{field}_mid2_8x": planted})
    assert out["val_selection_guard_tripped"] == 1.0
    assert out["val_selection_guard_excess_8x"] == math.inf
    assert out["val_guarded_ring_fidelity_mean"] == math.inf


def test_a_low_snr_ring_stays_unguarded_whatever_its_ratio() -> None:
    for ratio in (1.5, float("nan")):
        metrics = _clean() | {
            "val_ring_target_snr_high_8x": SNR_GUARD_MIN / 2,
            "val_ring_power_ratio_high_8x": ratio,
        }
        assert _run(metrics)["val_selection_guard_tripped"] == 0.0


@pytest.mark.parametrize("field", ["power_ratio", "target_snr"])
def test_a_missing_ring_guard_input_raises(field) -> None:
    metrics = _clean()
    del metrics[f"val_ring_{field}_high_8x"]
    with pytest.raises(ValueError, match=f"val_ring_{field}_high_8x"):
        _run(metrics)


@pytest.mark.parametrize("complete", [True, False])
def test_a_ring_missing_under_the_suffix_leaves_the_composite_unstamped(complete) -> None:
    """PLANTED: mid2 went ``_partial`` while mid1 did not; the composite must not score mid1 alone."""
    suffix = "_mean" if complete else "_mean_partial"
    metrics = _clean()
    metrics.pop("val_ring_nrmse_mid1_vs_zf_mean")
    metrics.pop("val_ring_nrmse_mid2_vs_zf_mean")
    metrics[f"val_ring_nrmse_mid1_vs_zf{suffix}"] = 0.8
    other = "_mean_partial" if complete else "_mean"
    metrics[f"val_ring_nrmse_mid2_vs_zf{other}"] = 0.6
    out = _run(metrics, complete=complete)
    assert not any(k.startswith("val_guarded_ring_fidelity") for k in out)
    assert out["val_selection_guard_tripped"] == 0.0
