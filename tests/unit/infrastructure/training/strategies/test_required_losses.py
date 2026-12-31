"""An arm declares the losses its strategy trains on, and their weights are what trains."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.config.schemas.loss import LossConfigSchema
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.loss_audit import verify_startup_losses
from spectramr.infrastructure.training.builders.loss_builder import LossBuilder
from spectramr.infrastructure.training.strategies.doob_bridge_strategy import DoobBridgeStrategy
from spectramr.infrastructure.training.strategies.equivariant_imaging_strategy import (
    EquivariantImagingStrategy,
)
from spectramr.infrastructure.training.strategies.loss_folding import inline_losses_for
from spectramr.infrastructure.training.strategies.required_losses import (
    refuse_missing_required_losses,
    required_losses_for,
)
from spectramr.infrastructure.validation.witness.checks import required_loss_checks as checks
from spectramr.infrastructure.validation.witness.registry import Severity
from spectramr.infrastructure.validation.witness.subject import WitnessSubject


def _arm(*entries: dict, **training) -> SimpleNamespace:
    losses = LossConfigSchema.model_validate(
        {"image_losses": list(entries), "policy": {"output_domain": "image"}}
    )
    return SimpleNamespace(losses=losses, training=SimpleNamespace(**training))


EPS = {"name": "eps_matching", "weight": 0.5}


def _verdict(arm, monkeypatch):
    monkeypatch.setattr(checks, "_resolve_strategy", lambda _s: DoobBridgeStrategy)
    return checks.required_losses_are_declared(WitnessSubject.for_audit(None, arm))


def test_planted_an_undeclared_objective_is_refused_by_run_and_audit(monkeypatch) -> None:
    arm = _arm()
    with pytest.raises(ConfigurationError, match=r"losses\.image_losses: - \{name: eps_matching"):
        refuse_missing_required_losses(DoobBridgeStrategy, arm)
    verdict = _verdict(arm, monkeypatch)
    assert verdict.passed is False and verdict.severity is Severity.ERROR
    assert verdict.yaml_keys == ("losses.image_losses",)


@pytest.mark.parametrize("weight", [0.5, 0.0])
def test_a_declared_objective_passes_at_any_weight(weight, monkeypatch) -> None:
    assert _verdict(_arm({**EPS, "weight": weight}), monkeypatch).passed


def test_planted_a_wrong_argument_is_refused(monkeypatch) -> None:
    verdict = _verdict(_arm({**EPS, "kwargs": {"criterion": "l3"}}), monkeypatch)
    assert verdict.passed is False and "unknown criterion 'l3'" in verdict.message


def test_the_builder_refuses_and_then_leaves_the_objective_to_the_strategy(monkeypatch) -> None:
    monkeypatch.setattr(LossBuilder, "_strategy_class", lambda _self: DoobBridgeStrategy)
    builder = LossBuilder.__new__(LossBuilder)
    builder._config, builder._losses = _arm(), {}
    with pytest.raises(ConfigurationError, match="does not declare"):
        builder.validate()
    builder._config = _arm(EPS)
    assert builder.validate() is builder
    assert builder._computed_by_strategy("eps_matching")
    assert not builder._computed_by_strategy("velocity_matching")


def test_startup_accepts_the_strategys_own_loss_only() -> None:
    inline = inline_losses_for(DoobBridgeStrategy, _arm(EPS))
    assert verify_startup_losses(_arm(EPS).losses, inline)
    with pytest.raises(Exception, match="eps_matching"):
        verify_startup_losses(_arm(EPS).losses)


@pytest.mark.parametrize(
    ("target", "robust", "name"),
    [
        ("measured", False, "measurement_consistency"),
        ("measured", True, "gsure_kspace"),
        ("alternate_repetition", False, "masked_kspace_l2"),
    ],
)
def test_equivariant_imaging_requires_the_anchor_its_block_selects(target, robust, name) -> None:
    block = SimpleNamespace(measurement_target=target, robust_correction=robust)
    arm = _arm(equivariant_imaging=block)
    assert required_losses_for(EquivariantImagingStrategy, arm) == {name: "kspace_losses"}
    assert name in inline_losses_for(EquivariantImagingStrategy, arm)


def _ei_arm(**entry) -> SimpleNamespace:
    losses = LossConfigSchema.model_validate(
        {
            "kspace_losses": [{"name": "measurement_consistency", "weight": 1.0, **entry}],
            "policy": {"output_domain": "image"},
        }
    )
    block = SimpleNamespace(measurement_target="input", robust_correction=False)
    return SimpleNamespace(losses=losses, training=SimpleNamespace(equivariant_imaging=block))


def test_the_health_check_accepts_a_loss_the_config_makes_required(monkeypatch) -> None:
    """The class alone does not name it, so a reader without the settings called it unbuildable."""
    from spectramr.infrastructure.validation.config_health_checker import ConfigHealthChecker

    checker = ConfigHealthChecker()
    monkeypatch.setattr(checker, "_resolve_strategy_class", lambda _c: EquivariantImagingStrategy)
    assert not [r for r in checker.check_declared_losses_registered(_ei_arm()) if not r.passed]


def test_planted_arguments_no_term_reads_are_refused() -> None:
    with pytest.raises(ConfigurationError, match="ignores entry kwargs"):
        refuse_missing_required_losses(EquivariantImagingStrategy, _ei_arm(kwargs={"p": 1}))


def test_a_required_registered_loss_is_built_by_the_strategy_only(monkeypatch) -> None:
    """``ssim`` is selectable, so the builder used to make a second module nothing called."""
    from spectramr.infrastructure.training.strategies.guided_sr_strategy import (
        GuidedSuperResolutionStrategy,
    )

    monkeypatch.setattr(LossBuilder, "_strategy_class", lambda _s: GuidedSuperResolutionStrategy)
    builder = LossBuilder.__new__(LossBuilder)
    builder._config = _arm({"name": "ssim", "weight": 1.0})
    assert builder._computed_by_strategy("ssim")
    assert not builder._computed_by_strategy("l1")
