"""Planted violations for ``divergence_projection_needs_phase_contrast_recon``."""

from __future__ import annotations

from types import SimpleNamespace

from spectramr.infrastructure.training.strategies.phase_contrast_recon_strategy import (
    PhaseContrastReconStrategy,
)
from spectramr.infrastructure.validation.witness.checks import divergence_projection_checks as dpc
from spectramr.infrastructure.validation.witness.subject import WitnessSubject


def _verdict(
    monkeypatch, strategy_cls: type | None, declared: bool = True, refusal: str | None = None
):
    knob = SimpleNamespace(weight_mm2=100.0) if declared else None
    settings = SimpleNamespace(
        validation=SimpleNamespace(scoring=SimpleNamespace(divergence_projection=knob))
    )
    monkeypatch.setattr(dpc, "_strategy_class", lambda _settings: (strategy_cls, refusal))
    return dpc.divergence_projection_needs_phase_contrast_recon(
        WitnessSubject.for_audit(None, settings)
    )


class _Other:
    pass


class _Subclass(PhaseContrastReconStrategy):
    pass


def test_planted_the_knob_on_another_strategy_is_an_error(monkeypatch) -> None:
    verdict = _verdict(monkeypatch, _Other)
    assert verdict.passed is False and "phase_contrast_recon" in verdict.message
    assert verdict.yaml_keys == (dpc.KNOB, "training.training_mode")


def test_planted_an_unresolvable_strategy_reports_the_factorys_own_reason(monkeypatch) -> None:
    verdict = _verdict(monkeypatch, None, refusal="unknown training_mode 'x'")
    assert verdict.passed is False
    assert "unknown training_mode 'x'" in verdict.message
    assert "never publish" not in verdict.message


def test_an_unrelated_factory_error_propagates_and_a_refusal_is_returned(monkeypatch) -> None:
    import pytest

    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training import strategy_factory

    def _raise(exc: Exception):
        def get_strategy_class(self, config):
            raise exc

        return get_strategy_class

    cls = strategy_factory.TrainingStrategyFactory
    monkeypatch.setattr(cls, "get_strategy_class", _raise(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        dpc._strategy_class(object())
    monkeypatch.setattr(cls, "get_strategy_class", _raise(ConfigurationError("no such mode")))
    assert dpc._strategy_class(object()) == (None, "no such mode")


def test_the_strategy_and_its_subclasses_pass(monkeypatch) -> None:
    assert _verdict(monkeypatch, PhaseContrastReconStrategy).passed is True
    assert _verdict(monkeypatch, _Subclass).passed is True


def test_an_absent_knob_passes_on_any_strategy(monkeypatch) -> None:
    assert _verdict(monkeypatch, _Other, declared=False).passed is True


def test_resolution_goes_through_the_strategy_factory() -> None:
    settings = SimpleNamespace(
        training=SimpleNamespace(training_mode="phase_contrast_recon", strategy_class=None)
    )
    assert dpc._strategy_class(settings) == (PhaseContrastReconStrategy, None)
