"""Build and forward DiffeomorphicSynthesisNet with and without bilinear upsampling."""

from __future__ import annotations

import pytest
import torch

from spectramr.models.generators.diffeomorphic_synthesis_net import DiffeomorphicSynthesisNet


@pytest.mark.parametrize("bilinear", [False, True])
def test_forward_shape_both_upsampling_modes(bilinear: bool) -> None:
    net = DiffeomorphicSynthesisNet(in_channels=2, out_channels=2, bilinear=bilinear)
    out = net(torch.randn(1, 2, 32, 32))
    assert out.shape == (1, 2, 32, 32)
