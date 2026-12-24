"""PIMN: the unrolled data-consistency step runs on a batch and reads the measurement."""

from __future__ import annotations

import pytest
import torch

from spectramr.models.generators.pimn import PIMN


@pytest.mark.parametrize(("batch", "channels"), [(1, 1), (1, 2), (3, 1), (3, 2)])
def test_forward_runs_on_a_batch_without_a_measurement(batch: int, channels: int) -> None:
    model = PIMN(num_cascades=2)
    out = model(torch.randn(batch, channels, 16, 16))
    assert out.shape == (batch, 1, 16, 16)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("mask_shape", [(3, 16, 16), (3, 1, 16, 16)])
def test_forward_accepts_a_measurement_and_either_mask_layout(mask_shape: tuple[int, ...]) -> None:
    model = PIMN(num_cascades=2)
    x = torch.randn(3, 2, 16, 16)
    kspace = model.operator.forward(torch.complex(x[:, 0], x[:, 1]))
    mask = (torch.rand(mask_shape) > 0.5).float()
    for ref in (kspace, kspace.unsqueeze(1), torch.stack([kspace.real, kspace.imag], dim=1)):
        assert model(x, ref_kspace=ref, mask=mask).shape == (3, 1, 16, 16)


def test_the_measurement_drives_the_output() -> None:
    model = PIMN(num_cascades=2)
    x = torch.randn(2, 2, 16, 16)
    mask = torch.ones(2, 16, 16)
    k_a = torch.randn(2, 16, 16, dtype=torch.complex64)
    k_b = torch.randn(2, 16, 16, dtype=torch.complex64)
    assert not torch.allclose(
        model(x, ref_kspace=k_a, mask=mask), model(x, ref_kspace=k_b, mask=mask)
    )


def test_a_consistent_estimate_has_zero_data_gradient() -> None:
    """With y = M F x and no prior or momentum, the step leaves x where it is."""
    model = PIMN(num_cascades=1)
    layer = model.layers[0]
    for p in layer.reg_net.parameters():
        torch.nn.init.zeros_(p)
    x = torch.randn(2, 2, 16, 16)
    mask = (torch.rand(2, 16, 16) > 0.5).float()
    y = model.operator.forward(torch.complex(x[:, 0], x[:, 1])) * mask
    torch.testing.assert_close(layer(x, x, y, mask), x, atol=1e-5, rtol=0)
