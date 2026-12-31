"""XDTA as the single-image translator its contrast-translation arm runs."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.models.generators.xdta import XDTA


def _model() -> XDTA:
    torch.manual_seed(0)
    return XDTA(
        image_size=32,
        win_tok=8,
        d_model=32,
        num_blocks=2,
        num_heads=2,
        win_attn=8,
        num_global=2,
        cross_every=2,
    ).eval()


def test_one_image_is_translated_to_one_image() -> None:
    """The reconstruction step calls ``forward(x)``; two required arguments stopped it."""
    model, x = _model(), torch.rand(2, 1, 32, 32)
    out = model(x)
    assert out.shape == x.shape and not out.is_complex()
    ones = torch.ones_like(x, dtype=torch.bool)
    assert torch.equal(out, model(fft2c(x), ones, x)[1])
    out.square().mean().backward()
    assert model.k_mask_proj.weight.grad.abs().sum() > 0  # ty: ignore[missing-union-attribute]


def test_kspace_without_its_initial_image_is_refused() -> None:
    x = torch.rand(1, 1, 32, 32)
    with pytest.raises(ValueError, match="x_init"):
        _model()(fft2c(x))


def test_a_token_list_conditions_like_its_batched_tensor() -> None:
    model, x = _model(), torch.rand(2, 1, 32, 32)
    named = model(x, cond=["T1", "3T"])
    assert torch.equal(named, model(x, cond=torch.tensor([[0, 8], [0, 8]])))
