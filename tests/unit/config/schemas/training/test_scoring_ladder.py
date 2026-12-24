"""``training.scoring_ladder`` is a typed block: a malformed declaration is refused at load."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.acceleration import AccelerationConfigSchema
from spectramr.config.schemas.training.base import TrainingStrategyConfigSchema
from spectramr.config.schemas.training.scoring_ladder import ScoringLadderConfigSchema

_VALID = {"undersampling": {}, "timesteps": 35, "support": "band"}


def test_a_valid_declaration_is_typed() -> None:
    ladder = ScoringLadderConfigSchema.model_validate(_VALID)
    assert ladder.undersampling == AccelerationConfigSchema()
    assert (ladder.timesteps, ladder.support) == (35, "band")


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ({**_VALID, "levels": [2]}, r"levels\n  Extra inputs are not permitted"),
        ({**_VALID, "timesteps": 1}, "equal to 2"),
        ({**_VALID, "timesteps": True}, "valid integer"),
        ({**_VALID, "support": "guess"}, "'band' or 'full'"),
        (
            {**_VALID, "undersampling": {"acceleration_typ": "x"}},
            r"unknown undersampling key\(s\) \['acceleration_typ'\]",
        ),
        ({"undersampling": {}, "timesteps": 35}, r"support\n  Field required"),
    ],
)
def test_a_malformed_declaration_is_refused(raw, match) -> None:
    with pytest.raises(ValidationError, match=match):
        ScoringLadderConfigSchema.model_validate(raw)


def test_the_training_block_mounts_it_and_refuses_a_typo() -> None:
    """Mounted, the block is no longer an extra='allow' raw dict that swallows typos."""
    training = TrainingStrategyConfigSchema(scoring_ladder=_VALID)
    assert isinstance(training.scoring_ladder, ScoringLadderConfigSchema)
    assert TrainingStrategyConfigSchema().scoring_ladder is None
    with pytest.raises(ValidationError, match=r"scoring_ladder\.suport"):
        TrainingStrategyConfigSchema(scoring_ladder={**_VALID, "suport": "band"})
