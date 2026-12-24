"""The 8x acquisition arms grade a one-channel prediction, so their target chain ends in one channel."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.builders.leaf.adapter_builders import (
    AdapterChainBuilder,
    apply_pre_loss_target,
)
from spectramr.infrastructure.physics.fft_ops import ifft2c

INPROGRESS = Path(__file__).resolve().parents[3] / "experiments/inprogress"
ARMS = (
    "learnable_acquisition/control_m4raw_fixed_8x_unet.yaml",
    "learnable_acquisition/exp_loupe_8x_brain.yaml",
    "learnable_acquisition/exp_pilot_8x_brain.yaml",
    "active_acquisition/exp_bald_8x_brain.yaml",
)


@pytest.mark.parametrize("arm", ARMS)
def test_the_target_is_the_rss_image_at_the_model_width(arm) -> None:
    config = TrainingSettings.from_yaml(INPROGRESS / arm)
    kspace = torch.randn(1, 4, 16, 24, dtype=torch.complex64)
    target = apply_pre_loss_target(AdapterChainBuilder(config.adapters).build(), kspace)
    assert target.shape == (1, config.model.out_channels, 16, 24)
    torch.testing.assert_close(target, ifft2c(kspace).abs().pow(2).sum(1, keepdim=True).sqrt())
