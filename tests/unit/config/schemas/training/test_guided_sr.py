"""``training.guided_sr``: defaults equal the old ``.get`` defaults; unknowns raise."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.training.guided_sr import GuidedSRConfigSchema


def test_the_defaults_are_the_values_the_strategy_used_when_a_key_was_absent() -> None:
    assert GuidedSRConfigSchema().model_dump() == {
        "reference_mode": "random_slice",
        "reference_slab_size": 1,
        "lambda_recon": 10.0,
        "lambda_adv": 1.0,
        "lambda_ref_consistency": 2.0,
        "lambda_content_preservation": 5.0,
        "ref_consistency_reduction": "mean",
        "content_reduction": "mean",
        "adv_reduction": "mean",
        "adv_weight": None,
        "adv_pos_weight": None,
        "ssim": {
            "window_size": 7,
            "sigma": 1.5,
            "data_range": 1.0,
            "k1": 0.01,
            "k2": 0.03,
            "reduction": "mean",
            "auto_range": True,
        },
        "hfen": {"kernel_size": 15, "sigma": 1.5, "normalize": True, "reduction": "mean"},
    }


@pytest.mark.parametrize(
    "block",
    [
        {"reference_mode": "random_slabs"},
        {"reference_slab_size": 0},
        {"lambda_recon": -1.0},
        {"lambda_perceptual": 1.5},  # no term reads it
        {"reference_slices": 1},  # logged only, never consumed
        {"ssim": {"window_size": 8}},
        {"ssim": {"win_size": 7}},
        {"hfen": {"kernel_size": 4}},
        {"hfen": {"unknown": 1}},
        {"adv_reduction": "none"},
        {"adv_pos_weight": 0.0},
    ],
    ids=[
        "unknown_mode",
        "empty_slab",
        "negative_weight",
        "unread_perceptual",
        "unread_slices",
        "even_ssim_window",
        "unknown_ssim_field",
        "even_hfen_kernel",
        "unknown_hfen_field",
        "unreduced_bce",
        "zero_pos_weight",
    ],
)
def test_a_misdeclared_block_raises(block: dict) -> None:
    with pytest.raises(ValidationError):
        GuidedSRConfigSchema(**block)
