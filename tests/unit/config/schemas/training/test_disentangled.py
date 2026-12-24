"""``training.disentangled``: defaults equal the old ``model_kwargs.get`` defaults; unknowns raise."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.training.disentangled import DisentangledConfigSchema


def test_the_defaults_are_the_values_the_strategy_used_when_a_key_was_absent() -> None:
    assert DisentangledConfigSchema().model_dump() == {
        "learnable_flip_angle": False,
        "bloch_sequence_by_contrast": None,
        "bloch_protocol_by_contrast": None,
        "enable_pcgrad": False,
        "dipole_pad_z": 0,
        "enable_fno_epg": False,
        "fno_epg_weights": None,
    }


@pytest.mark.parametrize(
    "block",
    [
        {"enable_pcgrd": True},  # unknown key
        {"dipole_pad_z": -1},
        {"enable_fno_epg": True},  # a random network is not an EPG
        {"fno_epg_weights": "w.pt"},  # nothing reads it
    ],
    ids=["unknown_key", "negative_pad", "flag_without_weights", "weights_without_flag"],
)
def test_a_misdeclared_block_raises(block: dict) -> None:
    with pytest.raises(ValidationError):
        DisentangledConfigSchema(**block)


def test_the_block_is_frozen() -> None:
    with pytest.raises(ValidationError):
        DisentangledConfigSchema().enable_pcgrad = True  # type: ignore[misc]
