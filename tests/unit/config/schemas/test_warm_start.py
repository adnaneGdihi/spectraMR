"""``model.warm_start``: the typed block and its mount."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.model import ModelConfigSchema
from spectramr.config.schemas.warm_start import WarmStartConfigSchema


def test_the_block_defaults_to_a_frozen_vae_and_nothing_to_load() -> None:
    block = WarmStartConfigSchema()
    assert (block.vae_checkpoint_path, block.freeze_vae, block.backbone_checkpoint) == (
        None,
        True,
        None,
    )
    assert block.mean_checkpoint is None
    assert WarmStartConfigSchema(mean_checkpoint="b/best.safetensors").mean_checkpoint


def test_an_unknown_key_is_refused() -> None:
    with pytest.raises(ValidationError, match="extra"):
        WarmStartConfigSchema(vae_path="x")


@pytest.mark.parametrize(
    "bad", [{"freeze_vae": "yes"}, {"freeze_vae": 1}, {"vae_checkpoint_path": 3}, {"mean_checkpoint": 3}]
)
def test_values_are_not_coerced(bad: dict) -> None:
    with pytest.raises(ValidationError):
        WarmStartConfigSchema(**bad)


def test_the_model_block_mounts_it() -> None:
    model = ModelConfigSchema(warm_start={"vae_checkpoint_path": "s1/best.safetensors"})
    assert model.warm_start == WarmStartConfigSchema(vae_checkpoint_path="s1/best.safetensors")
    assert ModelConfigSchema().warm_start is None
