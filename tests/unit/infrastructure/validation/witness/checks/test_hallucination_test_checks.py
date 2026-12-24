"""Planted violations for ``hallucination_test_has_a_reader``."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.config.schemas.validation import ValidationGatesConfigSchema
from spectramr.infrastructure.training.strategies.complex_kspace_diffusion_strategy import (
    ComplexKspaceDiffusionStrategy,
)
from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy
from spectramr.infrastructure.training.strategies.score_sde_config import SCORE_SDE_MODEL_TYPES
from spectramr.infrastructure.training.strategies.twin_dps_strategy import (
    TwinLikelihoodDPSStrategy,
)
from spectramr.infrastructure.training.strategies.virtual_fiducial_strategy import (
    ConcreteVirtualFiducialStrategy,
)
from spectramr.infrastructure.validation.witness import get_witness_registry
from spectramr.infrastructure.validation.witness.checks import hallucination_test_checks as htc
from spectramr.infrastructure.validation.witness.registry import Severity
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

_KEY = "validation.gates.hallucination_test"


def _verdict(monkeypatch, strategy_cls, *, enabled=True, undersampling=True, model=None):
    monkeypatch.setattr(htc, "_resolve_strategy", lambda _s: strategy_cls)
    gates = ValidationGatesConfigSchema(hallucination_test={"enabled": enabled})
    settings = SimpleNamespace(
        validation=SimpleNamespace(gates=gates),
        undersampling=SimpleNamespace() if undersampling else None,
        model=model,
    )
    return htc.hallucination_test_has_a_reader(WitnessSubject.for_audit(None, settings))


@pytest.mark.parametrize(
    ("strategy_cls", "undersampling", "reason"),
    [
        (ConcreteVirtualFiducialStrategy, True, "does not compute it"),
        # A diffusion subclass with its own validation_step never reaches the epilogue.
        (ComplexKspaceDiffusionStrategy, True, "does not compute it"),
        (DiffusionTrainingStrategy, False, "declares no undersampling"),
        (None, True, "could not be resolved"),
    ],
)
def test_an_enabled_test_nothing_computes_is_an_error(
    monkeypatch, strategy_cls, undersampling, reason
) -> None:
    verdict = _verdict(monkeypatch, strategy_cls, undersampling=undersampling)
    assert verdict.passed is False and verdict.severity is Severity.ERROR
    assert reason in verdict.message and verdict.yaml_keys == (_KEY,)


def test_a_score_sde_arm_is_an_error_and_its_model_without_an_sde_is_not(monkeypatch) -> None:
    def _model(**kwargs):
        return SimpleNamespace(model_type=sorted(SCORE_SDE_MODEL_TYPES)[0], model_kwargs=kwargs)

    sde = _model(sde_type="vesde", sigma_min=0.01, sigma_max=1.0)
    verdict = _verdict(monkeypatch, DiffusionTrainingStrategy, model=sde)
    assert verdict.passed is False and "score-SDE engine owns" in verdict.message
    assert _verdict(monkeypatch, DiffusionTrainingStrategy, model=_model()).passed is True


@pytest.mark.parametrize("strategy_cls", [DiffusionTrainingStrategy, TwinLikelihoodDPSStrategy])
def test_a_computed_test_passes(monkeypatch, strategy_cls) -> None:
    assert _verdict(monkeypatch, strategy_cls).passed is True


def test_a_disabled_test_passes_on_any_strategy(monkeypatch) -> None:
    assert _verdict(monkeypatch, ConcreteVirtualFiducialStrategy, enabled=False).passed is True


def test_the_witness_is_registered() -> None:
    assert "hallucination_test_has_a_reader" in {w.name for w in get_witness_registry().all()}
