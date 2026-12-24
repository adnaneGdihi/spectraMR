"""``training.disentangled_diffusion``: defaults equal the old ``.get`` defaults; unknowns raise."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.training.disentangled_diffusion import (
    DisentangledDiffusionConfigSchema,
)


def test_the_defaults_are_the_values_the_strategy_used_when_a_key_was_absent() -> None:
    block = DisentangledDiffusionConfigSchema()
    assert (block.lambda_noise, block.lambda_bloch_dc) == (1.0, 0.0)


@pytest.mark.parametrize(
    "block",
    [{"bloch_dc_interval": 5}, {"lambda_noise": -1.0}, {"lambda_bloch_dc": -0.1}],
    ids=["retired_interval", "negative_noise", "negative_bloch"],
)
def test_a_misdeclared_block_raises(block: dict) -> None:
    with pytest.raises(ValidationError):
        DisentangledDiffusionConfigSchema(**block)


def test_noise_reduction_defaults_to_the_old_literal_and_refuses_non_scalar() -> None:
    assert DisentangledDiffusionConfigSchema().noise_reduction == "mean"
    assert DisentangledDiffusionConfigSchema(noise_reduction="sum").noise_reduction == "sum"
    with pytest.raises(ValidationError, match="noise_reduction"):
        DisentangledDiffusionConfigSchema(noise_reduction="none")
