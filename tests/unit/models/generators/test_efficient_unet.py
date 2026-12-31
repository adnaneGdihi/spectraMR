"""efficient_unet builds only the layers its forward runs."""

import torch

from spectramr.models.generators.efficient_unet import EfficientUNetGenerator


def test_every_parameter_receives_a_gradient() -> None:
    model = EfficientUNetGenerator(in_channels=1, out_channels=1, features=[4, 8])
    model(torch.randn(2, 1, 16, 16)).square().mean().backward()
    assert [name for name, p in model.named_parameters() if p.grad is None] == []
