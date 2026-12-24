"""``check_selection_rule_metrics_declared``: a rule without its metrics is an error, with them it passes."""

from __future__ import annotations

from types import SimpleNamespace

from spectramr.config.schemas.enums import SelectionRule
from spectramr.infrastructure.validation.config_health_checker import ConfigHealthChecker

_REQUIRED = [
    "ring_nrmse_mid1",
    "ring_nrmse_mid2",
    "ring_power_ratio_mid1",
    "ring_power_ratio_mid2",
    "ring_power_ratio_high",
    "ring_target_snr_mid1",
    "ring_target_snr_mid2",
    "ring_target_snr_high",
    "fabrication_excess",
    "nse_hall",
]


def _cfg(rule: SelectionRule, compute: list[str] | None) -> SimpleNamespace:
    return SimpleNamespace(
        validation=SimpleNamespace(
            selection=SimpleNamespace(rule=rule), scoring=SimpleNamespace(compute=compute)
        )
    )


def test_rule_none_passes_without_metrics() -> None:
    result = ConfigHealthChecker().check_selection_rule_metrics_declared(
        _cfg(SelectionRule.NONE, None)
    )
    assert result.passed


def test_guarded_rule_with_every_metric_passes() -> None:
    result = ConfigHealthChecker().check_selection_rule_metrics_declared(
        _cfg(SelectionRule.GUARDED_RING_FIDELITY, list(_REQUIRED))
    )
    assert result.passed


def test_planted_missing_ring_metric_is_an_error() -> None:
    compute = [m for m in _REQUIRED if m != "ring_target_snr_mid2"]
    result = ConfigHealthChecker().check_selection_rule_metrics_declared(
        _cfg(SelectionRule.GUARDED_RING_FIDELITY, compute)
    )
    assert not result.passed
    assert result.severity == "error"
    assert "ring_target_snr_mid2" in result.message


def test_undeclared_compute_list_is_an_error_under_a_rule() -> None:
    result = ConfigHealthChecker().check_selection_rule_metrics_declared(
        _cfg(SelectionRule.GUARDED_RING_FIDELITY, None)
    )
    assert not result.passed


def _cfg_rungs(rule: SelectionRule, rungs: list[float], levels: list[float] | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        validation=SimpleNamespace(
            selection=SimpleNamespace(rule=rule, guard_accelerations=rungs),
            scoring=SimpleNamespace(compute=["hfen", *(m for m in _REQUIRED if not m.startswith("ring_nrmse"))]),
            cascade=SimpleNamespace(levels=levels),
        )
    )


def test_guarding_a_validated_rung_passes() -> None:
    result = ConfigHealthChecker().check_selection_rule_metrics_declared(
        _cfg_rungs(SelectionRule.GUARDED_HFEN_VS_ZF, [8.0, 32.0])
    )
    assert result.passed


def test_planted_guard_on_an_unvalidated_rung_is_an_error() -> None:
    result = ConfigHealthChecker().check_selection_rule_metrics_declared(
        _cfg_rungs(SelectionRule.GUARDED_HFEN_VS_ZF, [8.0, 32.0], levels=[2, 8])
    )
    assert not result.passed and "32.0" in result.message


def test_planted_guard_rungs_under_rule_none_are_an_unread_knob() -> None:
    result = ConfigHealthChecker().check_selection_rule_metrics_declared(
        _cfg_rungs(SelectionRule.NONE, [8.0, 32.0])
    )
    assert not result.passed and "rule is none" in result.message


def test_planted_guarded_hfen_without_ring_guard_inputs_is_an_error() -> None:
    """The power-ratio guard reads ring_power_ratio_* / ring_target_snr_*; without them it was skipped."""
    compute = ["hfen", "fabrication_excess", "nse_hall"]
    result = ConfigHealthChecker().check_selection_rule_metrics_declared(
        _cfg(SelectionRule.GUARDED_HFEN_VS_ZF, compute)
    )
    assert not result.passed
    assert "ring_power_ratio_mid1" in result.message


def test_guarded_hfen_with_its_guard_inputs_passes() -> None:
    compute = ["hfen", *(m for m in _REQUIRED if not m.startswith("ring_nrmse"))]
    result = ConfigHealthChecker().check_selection_rule_metrics_declared(
        _cfg(SelectionRule.GUARDED_HFEN_VS_ZF, compute)
    )
    assert result.passed


def test_planted_authored_default_guard_rungs_under_rule_none_are_an_unread_knob() -> None:
    """PLANTED: ``guard_accelerations: [8]`` written under rule none equals the default but is still unread."""
    from spectramr.config.schemas.validation import ValidationSelectionConfigSchema

    selection = ValidationSelectionConfigSchema(rule="none", guard_accelerations=[8])
    cfg = SimpleNamespace(validation=SimpleNamespace(selection=selection, scoring=SimpleNamespace(compute=None)))
    result = ConfigHealthChecker().check_selection_rule_metrics_declared(cfg)
    assert not result.passed and "rule is none" in result.message
    unwritten = SimpleNamespace(
        validation=SimpleNamespace(selection=ValidationSelectionConfigSchema(rule="none"), scoring=SimpleNamespace(compute=None))
    )
    assert ConfigHealthChecker().check_selection_rule_metrics_declared(unwritten).passed
