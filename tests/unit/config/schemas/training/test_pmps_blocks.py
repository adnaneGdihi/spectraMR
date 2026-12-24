"""The four strategy sub-blocks of ``training:`` are typed at load; flat spellings are refused."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.training.base import TrainingStrategyConfigSchema

pytestmark = [pytest.mark.unit]

_CELL = {"name": "R10", "n_real": 10, "n_synthetic": 0}
_BLOCKS = {
    "paired_synthesis": {
        "n_synthetic_pairs": 5,
        "output_root": "out",
        "tissue_prior": {
            "checkpoint": "a",
            "part": "ema",
            "timesteps": 4,
            "noise_schedule": "cosine",
            "prediction_type": "sample",
        },
        "corruption": {"checkpoint": "b", "part": "generator"},
    },
    "hardware_warp_calibration": {
        "pose_set_path": "p.json",
        "artifact_path": "a.json",
        "unit_id": "u",
        "software_version": "v",
    },
    "corruption_calibration": {"calibration_iters": 10},
    "data_efficiency_harness": {"real_paired_manifest": "m.json", "settings": [_CELL]},
}


@pytest.mark.parametrize("block", sorted(_BLOCKS))
def test_a_valid_block_loads_and_a_typo_fails_at_load(block: str) -> None:
    cfg = TrainingStrategyConfigSchema(**{block: _BLOCKS[block]})
    assert getattr(cfg, block) is not None
    with pytest.raises(ValidationError, match="not_a_knob"):
        TrainingStrategyConfigSchema(**{block: {**_BLOCKS[block], "not_a_knob": 1}})


@pytest.mark.parametrize(
    ("block", "leaf"),
    [
        ("paired_synthesis", "n_synthetic_pairs"),
        ("hardware_warp_calibration", "max_degree"),
        ("corruption_calibration", "calibration_iters"),
        ("data_efficiency_harness", "n_seeds_per_setting"),
    ],
)
def test_a_flat_legacy_knob_is_refused_naming_the_block_path(block: str, leaf: str) -> None:
    with pytest.raises(ValidationError, match=f"training.{block}.{leaf}"):
        TrainingStrategyConfigSchema(**{leaf: 1})
