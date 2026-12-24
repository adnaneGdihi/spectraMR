"""SPEC-LIFECYCLE-001 X1: the stage resolvers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.lifecycle_stage import (
    lifecycle_stage_of,
    resolve_lifecycle_stage,
)
from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
from spectramr.models.capabilities import StrategyCapabilities


class _Adapt:
    capabilities = StrategyCapabilities(lifecycle_stage=LifecycleStage.ADAPT)


class _Unannotated:
    capabilities = StrategyCapabilities()


class _TwoStages:
    capabilities = StrategyCapabilities(lifecycle_stage=LifecycleStage.PRETRAIN)

    @classmethod
    def resolve_lifecycle_stage(cls, config):
        return "adapt" if config.finetune else None


def test_a_class_serving_two_stages_resolves_by_config() -> None:
    assert resolve_lifecycle_stage(_TwoStages, SimpleNamespace(finetune=True)) is LifecycleStage.ADAPT
    assert resolve_lifecycle_stage(_TwoStages, SimpleNamespace(finetune=False)) is None


def test_an_unknown_stage_from_the_hook_raises() -> None:
    class _Bad:
        @classmethod
        def resolve_lifecycle_stage(cls, config):
            return "no_such_stage"

    with pytest.raises(ValueError):
        resolve_lifecycle_stage(_Bad, SimpleNamespace())


def test_the_calibration_strategy_resolves_calibrate_from_a_raw_config() -> None:
    raw = {"training": {"strategy_class": "calibration"}}
    assert lifecycle_stage_of(raw) is LifecycleStage.CALIBRATE


def test_resolves_the_declared_stage() -> None:
    assert resolve_lifecycle_stage(_Adapt, SimpleNamespace()) is LifecycleStage.ADAPT


def test_unannotated_class_resolves_none() -> None:
    assert resolve_lifecycle_stage(_Unannotated, SimpleNamespace()) is None


def test_stage_of_config_reads_the_declared_strategy_class(monkeypatch) -> None:
    monkeypatch.setattr(TrainingStrategyFactory, "get_strategy_class", lambda self, view: _Adapt)
    raw = {"training": {"training_mode": "gan"}}
    assert lifecycle_stage_of(raw) is LifecycleStage.ADAPT


def test_config_naming_no_strategy_has_no_stage() -> None:
    assert lifecycle_stage_of({"training": {}}) is None


def test_unknown_strategy_name_raises_not_none() -> None:
    with pytest.raises(ConfigurationError):
        lifecycle_stage_of({"training": {"training_mode": "no_such_strategy_w02"}})


def test_every_registered_strategy_resolves_a_stage_or_none_without_raising() -> None:
    import importlib

    paths = sorted(set(TrainingStrategyFactory.STRATEGY_CLASS_PATHS.values()))
    assert paths
    for path in paths:
        module_path, name = path.rsplit(".", 1)
        cls = getattr(importlib.import_module(module_path), name)
        stage = resolve_lifecycle_stage(cls, SimpleNamespace())
        assert stage is None or isinstance(stage, LifecycleStage), path
