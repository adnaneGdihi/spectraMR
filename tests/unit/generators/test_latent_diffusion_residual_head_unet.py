"""The residual head keeps the input's spatial shape."""

import torch

from spectramr.models.generators.latent_diffusion_residual_head_unet import _ResidualHeadUNet


def test_residual_head_preserves_the_image_shape() -> None:
    head = _ResidualHeadUNet(in_channels=1, out_channels=1, base_channels=8, depth=2)
    x = torch.randn(2, 1, 16, 16)
    assert head(x).shape == x.shape
