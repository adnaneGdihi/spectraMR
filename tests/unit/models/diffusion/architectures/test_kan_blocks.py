"""The KAN block chain names every option it hands the KAN conv layer."""

from __future__ import annotations

import inspect

import pytest
import torch

from spectramr.models.diffusion.architectures import kan_blocks
from spectramr.models.diffusion.architectures.kan_blocks import (
    DoubleConvWithKAN,
    DownWithKAN,
    UpWithKAN,
)
from spectramr.models.diffusion.architectures.kan_unet import RefinedKANUNet


def test_no_class_in_the_chain_takes_a_kwargs_bag() -> None:
    for cls in (RefinedKANUNet, DownWithKAN, UpWithKAN, DoubleConvWithKAN):
        params = inspect.signature(cls.__init__).parameters
        assert all(p.kind is not p.VAR_KEYWORD for p in params.values()), cls.__name__
        assert set(kan_blocks._LEAF_OPTIONS) <= set(params), cls.__name__


def test_only_the_set_options_reach_the_kan_layer(monkeypatch) -> None:
    seen: list[dict] = []

    class _Layer:
        def __new__(cls, *args, **kwargs):
            seen.append(kwargs)
            import torch.nn as nn

            return nn.Identity()

    monkeypatch.setattr(kan_blocks, "FastKANConv2DLayer", _Layer)
    DownWithKAN(4, 8, grid_size=3, dropout=0.2)
    assert seen and all(
        k == {"kernel_size": 3, "padding": 1, "grid_size": 3, "dropout": 0.2} for k in seen
    )


@pytest.mark.parametrize("kan_type", ["FastKAN", "WavKAN"])
def test_kan_unet_reads_its_timestep_and_condition(kan_type) -> None:
    """The KAN blocks took ``t_emb`` and dropped it, so the denoiser was blind to t."""
    torch.manual_seed(0)
    net = RefinedKANUNet(1, 1, base_dim=8, kan_type=kan_type, cond_channels=1).eval()
    x, cond = torch.randn(1, 1, 32, 32), torch.randn(1, 1, 32, 32)
    with torch.no_grad():
        early, late = (net(x, torch.tensor([t]), cond) for t in (5, 800))
        other = net(x, torch.tensor([5]), cond * 3 + 1)
    assert (early - late).abs().mean() > 1e-4
    assert (early - other).abs().mean() > 1e-6
    net(x, torch.tensor([5])).square().mean().backward()
    assert net.time_mlp[1].weight.grad.abs().sum() > 0  # ty: ignore[missing-union-attribute, not-callable]
