"""Planted violations for ``tto_objective_needs_declared_maps``."""

from __future__ import annotations

from types import SimpleNamespace

from spectramr.infrastructure.validation.witness.checks import tto_checks as tc
from spectramr.infrastructure.validation.witness.subject import WitnessSubject


def _verdict(model_type: str, declared: bool = True):
    knob = SimpleNamespace(objective="bloch_signal") if declared else None
    settings = SimpleNamespace(
        validation=SimpleNamespace(scoring=SimpleNamespace(test_time_optimization=knob)),
        model=SimpleNamespace(model_type=model_type),
    )
    return tc.tto_objective_needs_declared_maps(WitnessSubject.for_audit(None, settings))


def test_planted_a_model_without_declared_maps_is_an_error(monkeypatch) -> None:
    import spectramr.models.registry as registry

    class _NoKeys:
        pass

    monkeypatch.setattr(registry, "get_model_class", lambda name: _NoKeys)
    verdict = _verdict("hybrid_qmap_generator")
    assert verdict.passed is False and "declares no TISSUE_PARAM_KEYS" in verdict.message
    assert verdict.yaml_keys == (tc.KNOB, "model.model_type")


def test_planted_a_model_declaring_other_maps_is_an_error(monkeypatch) -> None:
    import spectramr.models.registry as registry

    class _Other:
        TISSUE_PARAM_KEYS = ("vx", "vy")

    monkeypatch.setattr(registry, "get_model_class", lambda name: _Other)
    verdict = _verdict("other")
    assert verdict.passed is False and "('rho', 't1', 't2')" in verdict.message


def test_the_bloch_bottleneck_declares_what_the_objective_needs() -> None:
    from spectramr.infrastructure.optimization.tto.objectives import TTO_OBJECTIVES
    from spectramr.models.generators.bloch_parameter_bottleneck import (
        BlochParameterBottleneckGenerator,
    )

    declared = BlochParameterBottleneckGenerator.TISSUE_PARAM_KEYS
    assert set(TTO_OBJECTIVES["bloch_signal"].required_keys) <= set(declared)


def test_an_absent_knob_passes_on_any_model() -> None:
    assert _verdict("anything", declared=False).passed is True
