"""Planted violations for ``undersampling_density_power_declared`` and ``_is_read``."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from spectramr.infrastructure.validation.witness.checks import density_power_checks as dpc
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

_C0 = Path(__file__).resolve().parents[6] / (
    "experiments/inprogress/kspace_filling/relaunch_c0/experiment_11_c0.yaml"
)


@pytest.fixture(scope="module")
def c0_raw() -> dict:
    return yaml.safe_load(_C0.read_text())


def _verdict(raw: dict):
    from spectramr.config.settings import TrainingSettings

    settings = TrainingSettings.settings_from_dict(raw)
    return dpc.undersampling_density_power_declared(WitnessSubject.for_audit(str(_C0), settings))


def test_c0_declares_it_and_passes(c0_raw) -> None:
    assert _verdict(c0_raw).passed is True


def test_an_undeclared_kspace_arm_is_refused_with_the_declaration_to_add(c0_raw) -> None:
    """Planted violation: the C0 block with its declaration removed."""
    raw = {**c0_raw, "undersampling": dict(c0_raw["undersampling"])}
    del raw["undersampling"]["density_power"]
    verdict = _verdict(raw)
    assert verdict.passed is False
    assert "undersampling.density_power is not declared" in verdict.message
    assert "Declare `density_power: 1.6` under `undersampling:`" in verdict.message
    assert verdict.yaml_keys == ("undersampling.density_power",)


def test_a_nested_schedule_kwargs_declaration_counts(c0_raw) -> None:
    raw = {**c0_raw, "undersampling": dict(c0_raw["undersampling"])}
    del raw["undersampling"]["density_power"]
    raw["model"] = {**raw["model"], "model_kwargs": dict(raw["model"]["model_kwargs"])}
    raw["model"]["model_kwargs"]["schedule_kwargs"] = {"density_power": 1.6}
    assert _verdict(raw).passed is True


def test_an_undeclared_ladder_block_is_refused() -> None:
    """Planted violation on the second surface: a baseline's scoring-ladder block."""
    from types import SimpleNamespace

    from spectramr.config.schemas.acceleration import AccelerationConfigSchema

    ladder = SimpleNamespace(
        undersampling=AccelerationConfigSchema(acceleration_type="density_nested")
    )
    settings = SimpleNamespace(
        model=SimpleNamespace(model_type="fdb_baseline", model_kwargs={}),
        training=SimpleNamespace(scoring_ladder=ladder),
    )
    defects = dpc.density_power_defects(settings)
    assert list(defects) == ["training.scoring_ladder.undersampling"]
    assert (
        "under `training.scoring_ladder.undersampling:`"
        in defects["training.scoring_ladder.undersampling"]
    )


def test_an_arm_that_builds_no_mask_process_is_not_judged() -> None:
    from types import SimpleNamespace

    settings = SimpleNamespace(
        model=SimpleNamespace(model_type="score_field_unet", model_kwargs={}),
        training=SimpleNamespace(scoring_ladder=None),
    )
    assert dpc.density_power_defects(settings) == {}


def _inert_verdict(raw: dict):
    from spectramr.config.settings import TrainingSettings

    settings = TrainingSettings.settings_from_dict(raw)
    return dpc.undersampling_density_power_is_read(WitnessSubject.for_audit(str(_C0), settings))


def _random(c0_raw: dict, *, declared: bool) -> dict:
    raw = {**c0_raw, "undersampling": dict(c0_raw["undersampling"])}
    raw["undersampling"]["acceleration_type"] = "random"
    raw["undersampling"].pop("mask_direction", None)
    raw["undersampling"]["allow_non_acquirable_mask"] = True
    if not declared:
        del raw["undersampling"]["density_power"]
    return raw


def test_a_family_that_does_not_read_it_needs_no_declaration(c0_raw) -> None:
    assert _verdict(_random(c0_raw, declared=False)).passed is True


def test_c0_reads_its_declaration(c0_raw) -> None:
    assert _inert_verdict(c0_raw).passed is True


def test_a_declaration_on_a_family_that_does_not_read_it_is_refused(c0_raw) -> None:
    """Planted violation: ``density_power`` on ``random`` (alias of ``random_cartesian``)."""
    verdict = _inert_verdict(_random(c0_raw, declared=True))
    assert verdict.passed is False
    assert "acceleration_type='random' does not read it" in verdict.message
    assert verdict.yaml_keys == ("undersampling.density_power",)


def test_a_nested_schedule_kwargs_declaration_on_a_non_reader_is_refused(c0_raw) -> None:
    """Planted violation, second spelling: ``model_kwargs.schedule_kwargs.density_power``."""
    raw = _random(c0_raw, declared=False)
    raw["model"] = {**raw["model"], "model_kwargs": dict(raw["model"]["model_kwargs"])}
    raw["model"]["model_kwargs"]["schedule_kwargs"] = {"density_power": 1.6}
    assert _inert_verdict(raw).passed is False


def test_an_inert_declaration_on_a_ladder_block_is_refused() -> None:
    """Planted violation on the second surface."""
    from types import SimpleNamespace

    from spectramr.config.schemas.acceleration import AccelerationConfigSchema

    block = AccelerationConfigSchema(acceleration_type="radial", density_power=1.6)
    settings = SimpleNamespace(
        model=SimpleNamespace(model_type="fdb_baseline", model_kwargs={}),
        training=SimpleNamespace(scoring_ladder=SimpleNamespace(undersampling=block)),
    )
    defects = dpc.inert_density_power_defects(settings)
    assert list(defects) == ["training.scoring_ladder.undersampling"]
