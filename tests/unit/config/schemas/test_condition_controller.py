"""``condition_controller`` block: unknown values raise, and it is mounted on the settings."""

from __future__ import annotations

import pytest

from spectramr.config.schemas.condition_controller import (
    ConditionControllerConfigSchema,
    ConditionControllerType,
)
from spectramr.config.settings import TrainingSettings


def test_the_block_is_mounted_and_frozen() -> None:
    assert "condition_controller" in TrainingSettings.model_fields
    block = ConditionControllerConfigSchema(type="uniform")
    assert block.type is ConditionControllerType.UNIFORM
    with pytest.raises(ValueError, match="frozen"):
        block.window = 3  # type: ignore[misc]  # ty: ignore[invalid-assignment]


@pytest.mark.parametrize(
    "bad",
    [
        {"type": "greedy"},
        {"type": "adaptive", "floor": 0.1},
        {"type": "adaptive", "window": 1},
        {"type": "adaptive", "stages": [{"from_epoch": 1, "anatomies": ["brain"]}]},
        {
            "type": "adaptive",
            "stages": [
                {"from_epoch": 0, "anatomies": ["brain"]},
                {"from_epoch": 0, "anatomies": ["knee"]},
            ],
        },
    ],
)
def test_illegal_blocks_are_refused(bad) -> None:
    with pytest.raises(ValueError):
        ConditionControllerConfigSchema(**bad)
