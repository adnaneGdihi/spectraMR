"""evidential_unet and guided_diffusion forward only what UNet names; the builder's extras stop there."""

import pytest
import torch

from spectramr.models.generators.evidential_unet import EvidentialUNet
from spectramr.models.generators.guided_diffusion_generator import GuidedDiffusionGenerator

# What the generator-kwargs resolver adds to every constructor that takes **kwargs.
_INJECTED = {
    "base_channels": 64,
    "depth": 3,
    "latent_dim": 256,
    "kan_type": "BSpline",
    "use_dc": False,
    "dc_method": "hard",
    "dc_weight": 1.0,
    "train_noise_level": 0.0,
}


def test_evidential_unet_accepts_the_injected_bag() -> None:
    with torch.device("meta"):
        model = EvidentialUNet(
            in_channels=1, out_channels=4, features=(32, 64, 128, 256), **_INJECTED
        )
    assert model.unet.config.depth == 3


def test_evidential_unet_takes_its_depth_from_the_widths() -> None:
    """The builder forwards ``model.depth``'s default of 4, which the U-Net refuses for 4 widths."""
    with torch.device("meta"):
        model = EvidentialUNet(in_channels=1, features=(32, 64, 128, 256), depth=4)
    assert model.unet.config.depth == 3


def test_guided_diffusion_accepts_the_injected_bag() -> None:
    with torch.device("meta"):
        model = GuidedDiffusionGenerator(
            in_channels=1, out_channels=1, features=(32, 64, 128, 256), **_INJECTED
        )
    assert model.generator.config.depth == 3


@pytest.mark.parametrize("cls", [EvidentialUNet, GuidedDiffusionGenerator])
def test_a_key_unet_does_not_name_is_dropped_not_raised(cls) -> None:
    with torch.device("meta"):
        cls(in_channels=1, features=(32, 64, 128, 256), not_a_unet_key=1)
