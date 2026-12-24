"""Planted violations for ``held_out_levels_have_a_reader``."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

from spectramr.config.schemas.physics import DigitalTwinConfig
from spectramr.config.schemas.validation import ValidationGatesConfigSchema
from spectramr.infrastructure.training.strategies.tto_strategy import ConcreteTTOStrategy
from spectramr.infrastructure.training.strategies.virtual_fiducial_strategy import (
    ConcreteVirtualFiducialStrategy,
)
from spectramr.infrastructure.validation.witness.checks import held_out_checks as hoc
from spectramr.infrastructure.validation.witness.registry import Severity, Stage, Tier
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

_KEY = "validation.gates.held_out_severity_grid"


def _settings(grid):
    gates = ValidationGatesConfigSchema(
        held_out_severity_eval=grid is not None, held_out_severity_grid=grid
    )
    return SimpleNamespace(
        validation=SimpleNamespace(gates=gates),
        model=SimpleNamespace(model_kwargs={}),
        physics=SimpleNamespace(digital_twin=DigitalTwinConfig(enabled=True, enable_motion=True)),
    )


def _verdict(settings, strategy_cls, monkeypatch):
    monkeypatch.setattr(hoc, "_resolve_strategy", lambda _s: strategy_cls)
    return hoc.held_out_levels_have_a_reader(WitnessSubject.for_audit(None, settings))


def test_a_grid_the_strategy_cannot_serve_is_an_error(monkeypatch) -> None:
    verdict = _verdict(_settings([2.0]), ConcreteTTOStrategy, monkeypatch)
    assert verdict.passed is False and verdict.severity is Severity.ERROR
    assert "no ground truth" in verdict.message and verdict.yaml_keys == (_KEY,)
    assert (verdict.stage, verdict.tier, verdict.category) == (Stage.DECLARE, Tier.T1, "dead_knob")
    assert verdict.class_ids


def test_a_served_grid_passes(monkeypatch) -> None:
    verdict = _verdict(_settings([1.5, 2.0, 3.0]), ConcreteVirtualFiducialStrategy, monkeypatch)
    assert verdict.passed is True and verdict.severity is Severity.INFO
    assert "severity [1.5, 2.0, 3.0]" in verdict.message


def test_the_gate_off_declares_nothing(monkeypatch) -> None:
    def _unreached(_s):
        raise AssertionError("resolved a strategy for an arm that declares no levels")

    monkeypatch.setattr(hoc, "_resolve_strategy", _unreached)
    subject = WitnessSubject.for_audit(None, _settings(None))
    assert hoc.held_out_levels_have_a_reader(subject).passed is True


def test_an_unresolved_strategy_is_an_error_not_a_pass(monkeypatch) -> None:
    verdict = _verdict(_settings([2.0]), None, monkeypatch)
    assert verdict.passed is False and "could not be resolved" in verdict.message


def test_reachable_from_a_cold_import_of_the_witness_package() -> None:
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import spectramr.infrastructure.validation.witness as w;"
            "from spectramr.infrastructure.validation.witness.registry import get_witness_registry;"
            "print('held_out_levels_have_a_reader' in {x.name for x in get_witness_registry().all()})",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip().splitlines()[-1] == "True"


def _twin_settings():
    from spectramr.config.schemas.held_out import HeldOutTwinConfigSchema

    twin = DigitalTwinConfig(enabled=True, marker_type="none", enable_motion=True)
    gates = ValidationGatesConfigSchema(
        held_out_severity_eval=True,
        held_out_twin=HeldOutTwinConfigSchema(levels=[1.0, 1.25, 1.5, 1.75], twin=twin),
    )
    return SimpleNamespace(
        validation=SimpleNamespace(gates=gates),
        model=SimpleNamespace(model_kwargs={}, input_type="image"),
        data=SimpleNamespace(),
    )


def test_a_twin_only_arm_reaches_the_blocker(monkeypatch) -> None:
    from spectramr.infrastructure.training.strategies.conformal_calibration_strategy import (
        ConformalCalibrationStrategy,
    )

    served = _verdict(_twin_settings(), ConformalCalibrationStrategy, monkeypatch)
    assert served.passed is True and "validation_twin [1.0, 1.25, 1.5, 1.75]" in served.message
    refused = _verdict(_twin_settings(), ConcreteVirtualFiducialStrategy, monkeypatch)
    assert refused.passed is False and "does not score the loaded input" in refused.message
    assert refused.yaml_keys == ("validation.gates.held_out_twin.levels",)


def test_accelerations_alone_reach_the_reader_check(monkeypatch) -> None:
    gates = ValidationGatesConfigSchema(held_out_severity_eval=True, held_out_accelerations=[12.0])
    settings = _settings(None)
    settings.validation = SimpleNamespace(gates=gates)
    verdict = _verdict(settings, ConcreteVirtualFiducialStrategy, monkeypatch)
    assert verdict.passed is False and "validation.gates.held_out_accelerations" in verdict.message
