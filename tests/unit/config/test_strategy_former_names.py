"""The frozen former-key table: read only to name a replacement in an error."""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from spectramr.config.strategy_former_names import (
    NEVER_IMPLEMENTED_STRATEGY_NAMES,
    RETIRED_STRATEGY_NAMES,
    retirement_message,
)
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
from spectramr.infrastructure.validation.config_validation import (
    _validate_training_mode_dispatchable,
)

TABLE = TrainingStrategyFactory.STRATEGY_CLASS_PATHS


def _config(**training: object) -> SimpleNamespace:
    return SimpleNamespace(
        training=SimpleNamespace(**{"strategy_class": None, "training_mode": None, **training})
    )


def test_no_former_name_is_a_registered_key() -> None:
    assert {n for n in RETIRED_STRATEGY_NAMES if n in TABLE} == set()
    assert {n for n in NEVER_IMPLEMENTED_STRATEGY_NAMES if n in TABLE} == set()


def test_a_strategy_that_became_an_operation_is_refused_naming_it() -> None:
    from spectramr.config.strategy_former_names import OPERATION_REPLACED_STRATEGY_NAMES
    from spectramr.infrastructure.checkpoint_ops.registry import CHECKPOINT_OPS

    for former, operation in OPERATION_REPLACED_STRATEGY_NAMES.items():
        assert former not in TABLE and operation in CHECKPOINT_OPS
        assert f"'{former}' is now checkpoint operation {operation}: spectramr checkpoint-op run" in (
            retirement_message(former)
        )
        with pytest.raises(ConfigurationError, match=f"checkpoint operation {operation}"):
            TrainingStrategyFactory().get_strategy_class(_config(training_mode=former))
        (message,) = _validate_training_mode_dispatchable({"training": {"training_mode": former}})
        assert f"checkpoint operation {operation}" in message


def test_every_replacement_is_a_registered_key() -> None:
    assert {c for c in RETIRED_STRATEGY_NAMES.values() if c not in TABLE} == set()


@pytest.mark.parametrize("former", sorted(RETIRED_STRATEGY_NAMES))
def test_a_retired_strategy_class_raises_naming_its_replacement(former: str) -> None:
    with pytest.raises(
        ConfigurationError, match=re.escape(f"use '{RETIRED_STRATEGY_NAMES[former]}'")
    ):
        TrainingStrategyFactory().get_strategy_class(_config(strategy_class=former))


@pytest.mark.parametrize("former", sorted(RETIRED_STRATEGY_NAMES))
def test_a_retired_training_mode_raises_naming_its_replacement(former: str) -> None:
    with pytest.raises(
        ConfigurationError, match=re.escape(f"use '{RETIRED_STRATEGY_NAMES[former]}'")
    ):
        TrainingStrategyFactory().get_strategy_class(_config(training_mode=former))
    (message,) = _validate_training_mode_dispatchable({"training": {"training_mode": former}})
    assert f"use '{RETIRED_STRATEGY_NAMES[former]}'" in message


@pytest.mark.parametrize("former", sorted(NEVER_IMPLEMENTED_STRATEGY_NAMES))
def test_a_never_implemented_name_says_so(former: str) -> None:
    with pytest.raises(ConfigurationError, match=r"never had an implementation.*'reconstruction'"):
        TrainingStrategyFactory().get_strategy_class(_config(strategy_class=former))


def test_the_table_is_never_used_to_resolve() -> None:
    assert retirement_message("diffusion") is None
    assert retirement_message(None) is None
    with pytest.raises(ConfigurationError):
        TrainingStrategyFactory()._load_strategy_class("tto")


def test_flow_matching_resolves_to_its_dedicated_class() -> None:
    cls = TrainingStrategyFactory().get_strategy_class(_config(strategy_class="flow_matching"))
    assert cls.__name__ == "FlowMatchingStrategy"
    assert cls.capabilities.paradigm == "flow_matching"


def test_ttt_keeps_its_dedicated_class() -> None:
    cls = TrainingStrategyFactory().get_strategy_class(_config(strategy_class="ttt"))
    assert cls.__name__ == "TttAdaptationStrategy"
    tto = TrainingStrategyFactory().get_strategy_class(
        _config(strategy_class="test_time_optimization")
    )
    assert tto.__name__ == "ConcreteTTOStrategy"


def test_ssl_names_a_family_not_a_method() -> None:
    assert "ssl" not in TABLE
    message = "ssl named a family; select the method: mae, dino, contrastive, jepa"
    with pytest.raises(ConfigurationError, match=re.escape(message)):
        TrainingStrategyFactory().get_strategy_class(_config(training_mode="ssl"))
    with pytest.raises(ConfigurationError, match=re.escape(message)):
        TrainingStrategyFactory().get_strategy_class(_config(strategy_class="ssl"))
    (found,) = _validate_training_mode_dispatchable({"training": {"training_mode": "ssl"}})
    assert message in found
