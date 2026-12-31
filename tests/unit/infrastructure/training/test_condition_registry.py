"""Both config values resolve through the registry, and nothing else does."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from spectramr.config.schemas.condition_controller import ConditionControllerType
from spectramr.infrastructure.training.condition_registry import (
    CONDITION_CONTROLLERS,
    create_condition_controller,
    register_condition_controller,
)


def test_the_registry_holds_exactly_the_schema_values() -> None:
    assert sorted(CONDITION_CONTROLLERS) == sorted(t.value for t in ConditionControllerType)


def test_an_unknown_type_and_a_double_registration_raise() -> None:
    with pytest.raises(ValueError, match=r"unknown condition_controller\.type"):
        create_condition_controller(cast(Any, SimpleNamespace(type="greedy")))
    with pytest.raises(ValueError, match="already registered"):
        register_condition_controller("uniform")(cast(Any, dict))
