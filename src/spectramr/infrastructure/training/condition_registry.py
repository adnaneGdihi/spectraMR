"""The condition controllers selectable by ``condition_controller.type``."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from spectramr.config.schemas.condition_controller import ConditionControllerConfigSchema
from spectramr.infrastructure.training.condition_controller import ConditionController
from spectramr.infrastructure.training.condition_plan import capped_shares

__all__ = ["CONDITION_CONTROLLERS", "create_condition_controller", "register_condition_controller"]

CONDITION_CONTROLLERS: dict[str, type[ConditionController]] = {}


def register_condition_controller(
    name: str,
) -> Callable[[type[ConditionController]], type[ConditionController]]:
    def decorate(cls: type[ConditionController]) -> type[ConditionController]:
        if CONDITION_CONTROLLERS.setdefault(name, cls) is not cls:
            raise ValueError(f"condition controller {name!r} is already registered")
        return cls

    return decorate


def create_condition_controller(
    config: ConditionControllerConfigSchema, **kwargs: Any
) -> ConditionController:
    try:
        cls = CONDITION_CONTROLLERS[config.type]
    except KeyError:
        raise ValueError(
            f"unknown condition_controller.type {config.type!r}; "
            f"registered: {sorted(CONDITION_CONTROLLERS)}"
        ) from None
    return cls(config, **kwargs)


@register_condition_controller("uniform")
class UniformConditionController(ConditionController):
    def fresh_shares(self, progress: Sequence[float]) -> np.ndarray:
        return np.full(len(progress), 1.0 / len(progress))


@register_condition_controller("adaptive")
class AdaptiveConditionController(ConditionController):
    """Learning progress, not raw error: flat cells, easy or unlearnable, fall to the floor."""

    def fresh_shares(self, progress: Sequence[float]) -> np.ndarray:
        return capped_shares(progress, self.config.floor_share, self.config.cell_cap)
