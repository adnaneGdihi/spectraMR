"""The regularisers of the unrolled baselines: fastMRI NormUnet and MoDL's residual CNN."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from spectramr.models.blocks.unrolled_denoisers import ModlResidualCNN, NormUnet


def test_norm_unet_keeps_a_shape_that_is_not_a_power_of_two() -> None:
    """The U-Net halves the grid ``pools`` times; NormUnet pads to a multiple and crops back."""
    net = NormUnet(chans=4, pools=2)
    x = torch.randn(3, 2, 21, 18)
    assert net(x).shape == x.shape


def test_norm_unet_survives_an_all_zero_sample() -> None:
    net = NormUnet(chans=2, pools=1)
    x = torch.zeros(2, 2, 8, 8)
    x[1] = torch.randn(2, 8, 8)
    x.requires_grad_(True)
    out = net(x)
    out.pow(2).sum().backward()
    assert torch.isfinite(out).all() and torch.isfinite(x.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())


@pytest.mark.parametrize("scale", [1e-8, 1e-3, 1.0, 1e3])
def test_norm_unet_is_scale_equivariant(scale: float) -> None:
    """No absolute floor on the std: any non-zero scale is handled exactly."""
    torch.manual_seed(0)
    net = NormUnet(chans=4, pools=2)
    x = torch.randn(2, 2, 16, 12)
    with torch.no_grad():
        ref, out = net(x), net(x * scale) / scale
    assert ((out - ref).norm() / ref.norm()) < 1e-5


def test_modl_cnn_is_the_identity_at_initialisation() -> None:
    """The last BN gain starts at zero, so ``x + net(x)`` is ``x`` at any input scale."""
    cnn = ModlResidualCNN(features=8, layers=5, momentum=0.1)
    for scale in (1e-3, 1.0, 1e3):
        x = torch.randn(2, 2, 12, 12) * scale
        torch.testing.assert_close(cnn(x), x, rtol=0, atol=0)
    assert sum(isinstance(m, nn.Conv2d) for m in cnn.net) == 5


def test_modl_cnn_passes_its_momentum_to_every_batch_norm() -> None:
    cnn = ModlResidualCNN(features=4, layers=3, momentum=0.025)
    momenta = {m.momentum for m in cnn.net if isinstance(m, nn.BatchNorm2d)}
    assert momenta == {0.025} and cnn.momentum == 0.025


@pytest.mark.parametrize("momentum", [0.0, 1.5])
def test_modl_cnn_refuses_a_momentum_outside_0_1(momentum: float) -> None:
    with pytest.raises(ValueError, match="momentum"):
        ModlResidualCNN(features=4, layers=3, momentum=momentum)
