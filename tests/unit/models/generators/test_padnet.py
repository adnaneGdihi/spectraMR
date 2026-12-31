"""PaDNet called as an image translator (GAN / reconstruction arms)."""

import math

import pytest
import torch

from spectramr.models.generators.padnet import PaDNet


def test_the_image_forward_trains_the_network_and_stays_bounded() -> None:
    """Without timesteps the forward is differentiable and renders positive q-maps."""
    torch.manual_seed(0)
    net = PaDNet()
    out = net(torch.rand(1, 1, 32, 32))
    assert out.shape == (1, 1, 32, 32)
    lowest, highest = out.detach().aminmax()
    assert lowest >= 0.0
    assert highest < 100.0
    out.mean().backward()
    for part in (net.encoder, net.diffusion_model):
        assert any(p.grad is not None and bool(p.grad.any()) for p in part.parameters())


def test_the_image_forward_honours_the_sequence_parameters() -> None:
    """A longer echo time renders a darker image from the same q-maps."""
    q_maps = torch.cat([torch.full((1, 1, 4, 4), v) for v in (1000.0, 100.0, 1.0)], dim=1)
    out = PaDNet()._render(q_maps, {"te": 100.0})
    spin_echo = (1 - math.exp(-500.0 / 1000.0)) * math.exp(-1.0)
    assert torch.allclose(out, torch.full_like(out, spin_echo))


def test_a_repetition_time_per_sample_saturates_each_sample() -> None:
    q_maps = torch.cat([torch.full((2, 1, 4, 4), v) for v in (1000.0, 100.0, 1.0)], dim=1)
    out = PaDNet()._render(q_maps, {"tr": torch.tensor([500.0, 5500.0]), "te": 0.0})  # ty: ignore[invalid-argument-type]
    expected = torch.tensor([1 - math.exp(-0.5), 1 - math.exp(-5.5)])
    assert torch.allclose(out.amax(dim=(1, 2, 3)), expected)


@pytest.mark.parametrize("channel", [0, 1, 2])
def test_the_rendering_carries_gradient_to_every_map(channel: int) -> None:
    q_maps = torch.cat([torch.full((1, 1, 4, 4), v) for v in (1000.0, 100.0, 1.0)], dim=1)
    q_maps.requires_grad_(True)
    PaDNet()._render(q_maps, {}).sum().backward()
    assert bool(q_maps.grad[:, channel].all())  # ty: ignore[not-subscriptable]


@pytest.mark.parametrize("t2", [0.3, 0.1, 1e-3])
def test_the_rendering_gradient_is_finite_where_the_signal_underflows(t2: float) -> None:
    q_maps = (
        torch.tensor([1000.0, t2, 1.0]).view(1, 3, 1, 1).expand(1, 3, 4, 4).clone().requires_grad_()
    )
    PaDNet()._render(q_maps, {}).sum().backward()
    assert torch.isfinite(q_maps.grad).all()  # ty: ignore[invalid-argument-type]
