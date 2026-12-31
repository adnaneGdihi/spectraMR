"""The ``data.solver_items`` block."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.data.solver_items import SolverItemsConfigSchema


def test_the_block_names_references_and_what_they_are_known_up_to() -> None:
    block = SolverItemsConfigSchema(score=["chi", "mask"], up_to={"chi": "constant"})
    assert block.model_dump() == {"score": ["chi", "mask"], "up_to": {"chi": "constant"}}
    assert SolverItemsConfigSchema().score == []


@pytest.mark.parametrize(
    "given",
    [
        {"score": ["a", "a"]},
        {"score": ["a"], "up_to": {"b": "scale"}},
        {"score": ["a"], "up_to": {"a": "offset"}},
        {"scored": ["a"]},
    ],
)
def test_planted_a_wrong_block_raises(given) -> None:
    with pytest.raises(ValidationError):
        SolverItemsConfigSchema(**given)
