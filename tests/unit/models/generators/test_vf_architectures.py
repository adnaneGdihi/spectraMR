"""Constructor contract of the cascade-residual and deep-unfolding generators."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.models.generators.vf_architectures import (
    CascadeResidualGenerator,
    DeepUnfoldingGenerator,
)
from spectramr.models.init_registry import populate_model_registry

# model_kwargs of experiment_115_cascade_residual and experiment_112_deep_unfolding.
CASCADE_ARM = {
    "features": [32, 64, 128, 256, 512],
    "num_cascades": 5,
    "blocks_per_cascade": 3,
    "residual_connection": True,
}
UNFOLDING_ARM = {
    "num_cascades": 8,
    "learnable_step_size": True,
    "prox_type": "learned",
}


@pytest.fixture(scope="module", autouse=True)
def _registry():
    populate_model_registry()


def test_the_arm_spellings_build_the_network_they_name() -> None:
    cascade = CascadeResidualGenerator(in_channels=1, out_channels=1, **CASCADE_ARM)
    assert len(cascade.cascades) == 5
    unfolding = DeepUnfoldingGenerator(in_channels=1, out_channels=1, **UNFOLDING_ARM)
    assert len(unfolding.step_sizes) == 8
    assert all(p.requires_grad for p in unfolding.step_sizes)


@pytest.mark.parametrize(
    ("cls", "kwargs", "match"),
    [
        (CascadeResidualGenerator, {"blocks_per_cascade": 4}, "disagrees with num_blocks"),
        (CascadeResidualGenerator, {"residual_connection": False}, "is not built"),
        (DeepUnfoldingGenerator, {"learnable_step_size": False}, "is not built"),
        (DeepUnfoldingGenerator, {"prox_type": "soft_threshold"}, "is not built"),
    ],
)
def test_a_value_the_network_does_not_build_raises(cls, kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        cls(**kwargs)


@pytest.mark.parametrize("cls", [CascadeResidualGenerator, DeepUnfoldingGenerator])
def test_an_unknown_keyword_is_not_absorbed(cls) -> None:
    with pytest.raises(TypeError):
        cls(not_a_parameter=1)


def test_cascade_residual_stages_carry_one_skip_each() -> None:
    """With zeroed blocks the features pass through; a second skip made them 2**num_cascades larger."""
    model = CascadeResidualGenerator(in_channels=1, out_channels=1, num_cascades=5, features=[4])
    for parameter in model.cascades.parameters():
        torch.nn.init.zeros_(parameter)
    x = torch.rand(1, 1, 16, 16)
    seen = []
    model.head.register_forward_pre_hook(lambda module, args: seen.append(args[0].detach()))
    model.eval()(x)
    assert torch.allclose(seen[0], torch.relu(model.stem(x)))


def _unfolding_problem(channels: int = 2):
    torch.manual_seed(0)
    truth = torch.randn(2, channels, 16, 16)
    mask = (torch.rand(2, 1, 1, 16) < 0.5).float()
    kspace = mask * fft2c(torch.complex(truth[:, 0:1], truth[:, 1:2]))
    zero_filled = torch.view_as_real(ifft2c(kspace)[:, 0]).movedim(-1, 1)
    return truth, mask, kspace, zero_filled


def test_unfolding_steps_reach_the_measurement() -> None:
    """With identity prox blocks a unit step puts the measured lines back."""
    truth, mask, kspace, _ = _unfolding_problem()
    model = DeepUnfoldingGenerator(in_channels=2, out_channels=2, num_cascades=1)
    for p in model.prox_blocks.parameters():
        torch.nn.init.zeros_(p)
    torch.nn.init.dirac_(model.output_proj.weight)
    torch.nn.init.zeros_(model.output_proj.bias)  # ty: ignore[invalid-argument-type]
    model.step_sizes[0].data.fill_(1.0)
    start = truth + torch.randn_like(truth)
    out = model(start, kspace_measured=kspace, mask=mask)
    measured = mask * fft2c(torch.complex(out[:, 0:1], out[:, 1:2]))
    torch.testing.assert_close(measured, kspace, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("channels", [1, 2])
def test_every_unfolding_step_size_is_trained(channels: int) -> None:
    _, mask, kspace, zero_filled = _unfolding_problem()
    model = DeepUnfoldingGenerator(in_channels=channels, out_channels=channels, num_cascades=3)
    given = kspace if channels == 2 else None
    model(zero_filled[:, :channels], kspace_measured=given, mask=mask).square().sum().backward()
    assert all(p.grad is not None and p.grad.abs() > 0 for p in model.step_sizes)


def test_unfolding_refuses_a_measurement_of_another_image() -> None:
    _, mask, kspace, zero_filled = _unfolding_problem()
    model = DeepUnfoldingGenerator(in_channels=2, out_channels=2, num_cascades=1)
    with pytest.raises(ValueError, match="not the measurement"):
        model(zero_filled, kspace_measured=kspace.repeat(1, 4, 1, 1), mask=mask)
