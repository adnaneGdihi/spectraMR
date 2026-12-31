"""What the ``solver_items`` route refuses from config alone."""

from __future__ import annotations

import pytest

from spectramr.config.settings import TrainingSettings
from spectramr.data.plane_spec.solver_items_options import (
    require_items_served,
    solver_items_defects,
    solver_items_split,
)
from spectramr.data.precision import PrecisionPlan
from tests.unit.data._solver_items import ARM

DATA = TrainingSettings.from_yaml(ARM).data


def _with(block: str, **update):
    part = getattr(DATA, block).model_copy(update=update)
    return DATA.model_copy(update={block: part})


def test_the_shipped_arm_is_served() -> None:
    assert solver_items_defects(DATA) == []
    kind, options = solver_items_split(DATA, validation=True, precision=PrecisionPlan())
    assert isinstance(kind, str) and dict(options)["kspace_roles"] == []


@pytest.mark.parametrize(
    ("data", "key"),
    [
        (_with("solver_items", score=[]), "data.solver_items.score"),
        (_with("precision", mode="half"), "data.precision.mode"),
        (_with("processing", enable_kspace_normalization=True), "data.processing.enable_kspace_normalization"),
        (_with("processing", enable_log_scaling=True), "data.processing.enable_log_scaling"),
    ],
)  # fmt: skip
def test_planted_each_undelivered_option_is_named(data, key: str) -> None:
    assert [k for k, _ in solver_items_defects(data)] == [key]
    with pytest.raises(ValueError):
        require_items_served(data)
