"""Shape tests of the fine-tune anchor declaration (SPEC-LIFECYCLE-001 F5, F6); green."""

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.training.fine_tune import AnchorSchema, FineTuneSchema


def test_the_anchor_takes_an_importance_and_a_positive_weight() -> None:
    a = AnchorSchema(importance="fisher", weight=0.5)
    assert (a.importance, a.weight) == ("fisher", 0.5)
    assert FineTuneSchema().anchor is None


@pytest.mark.parametrize(
    "bad",
    [
        {"importance": "diag", "weight": 1.0},
        {"importance": "fisher", "weight": 0.0},
        {"importance": "uniform", "weight": 1.0, "lr": 1},
    ],
)
def test_an_unknown_importance_a_zero_weight_or_a_foreign_key_raises(bad) -> None:
    with pytest.raises(ValidationError):
        AnchorSchema(**bad)


def test_the_declaration_is_not_mounted_on_the_training_settings() -> None:
    from spectramr.config.settings import TrainingSettings

    assert "fine_tune" not in TrainingSettings.model_fields
