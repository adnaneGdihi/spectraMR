"""A swept ``model.<field>`` that ``model_kwargs`` contradicts is refused, not silently overridden."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import yaml

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.builders.generator_kwargs_sweep import apply_model_field_sweep
from spectramr.infrastructure.builders.model_kwarg_relocations import (
    misplaced_model_kwargs,
    refuse_misplaced_model_kwargs,
)
from tests.utils.minimal_settings import _FIXTURE_DIR

_TYPE = "anisotropic_voxel_generator"


def _settings(model_kwargs: dict, **model: object) -> TrainingSettings:
    base = yaml.safe_load((_FIXTURE_DIR / "reconstruction.yaml").read_text())
    base["model"] = {"model_type": _TYPE, "model_kwargs": model_kwargs, **model}
    return TrainingSettings.settings_from_dict(base)


def test_a_contradicting_copy_raises_naming_both_paths_and_values() -> None:
    settings = _settings({"base_channels": 16}, base_channels=8)
    assert "base_channels" in misplaced_model_kwargs(settings)
    with pytest.raises(ValueError) as info:
        refuse_misplaced_model_kwargs(settings)
    message = str(info.value)
    assert "model.base_channels=8" in message
    assert "model.model_kwargs.base_channels=16" in message


def test_an_equal_copy_is_not_refused() -> None:
    settings = _settings({"base_channels": 8}, base_channels=8)
    assert "base_channels" not in misplaced_model_kwargs(settings)
    refuse_misplaced_model_kwargs(settings)


def test_a_kwargs_only_value_still_applies() -> None:
    settings = _settings({"base_channels": 16})
    assert "base_channels" not in misplaced_model_kwargs(settings)
    refuse_misplaced_model_kwargs(settings)
    swept = apply_model_field_sweep(dict(settings.model.model_kwargs), settings)
    assert swept.kwargs["base_channels"] == 16


def test_a_field_at_its_default_does_not_contradict() -> None:
    """Not in ``model_fields_set``: the default is not a declaration."""
    settings = _settings({"base_channels": 16})
    assert "base_channels" not in settings.model.model_fields_set
    assert settings.model.base_channels != 16
    refuse_misplaced_model_kwargs(settings)


def test_a_stand_in_without_a_field_set_is_not_judged() -> None:
    from spectramr.infrastructure.builders.model_field_judge import judge_model_field_contradictions

    stub = SimpleNamespace(
        model=SimpleNamespace(model_kwargs={"base_channels": 16}, base_channels=8)
    )
    assert judge_model_field_contradictions(stub) == {}
