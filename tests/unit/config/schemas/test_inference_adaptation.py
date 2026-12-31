"""The options of an adaptation at inference."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.inference_adaptation import InferenceAdaptationConfig

GOOD = {"objective": "replay", "steps": 2, "learning_rate": 1e-3}


@pytest.mark.parametrize(
    "bad",
    [{"objective": "guess"}, {"steps": 0}, {"learning_rate": 0.0}, {"parameters": []}, {"lr": 1}],
)
def test_a_value_outside_the_options_raises(bad) -> None:
    assert InferenceAdaptationConfig(**GOOD).parameters is None
    with pytest.raises(ValidationError):
        InferenceAdaptationConfig(**{**GOOD, **bad})
