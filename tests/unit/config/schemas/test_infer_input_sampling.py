"""``data.modes.infer.input_sampling`` takes two values and is read only by the infer block."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.data import DataModesSchema, ModeConfigSchema


@pytest.mark.parametrize("value", ["retrospective", "acquired"])
def test_infer_block_accepts_either_value(value):
    assert (
        DataModesSchema(infer=ModeConfigSchema(input_sampling=value)).infer.input_sampling == value
    )


def test_unknown_value_is_rejected():
    with pytest.raises(ValidationError):
        ModeConfigSchema(input_sampling="fully_sampled")


@pytest.mark.parametrize("block", ["train", "val", "eval"])
def test_the_knob_is_rejected_outside_the_infer_block(block):
    with pytest.raises(ValidationError, match="read only by the infer route"):
        # val must be a full-volume sampler to get past its own validator.
        DataModesSchema(
            **{block: ModeConfigSchema(input_sampling="acquired", sampler={"type": "full"})}
        )


def test_absent_knob_is_allowed_everywhere():
    assert DataModesSchema(infer=ModeConfigSchema()).infer.input_sampling is None
