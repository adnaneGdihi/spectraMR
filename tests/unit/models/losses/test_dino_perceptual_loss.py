"""``DINOv2PerceptualLoss`` layer indices and ``spatial``, against a stub backbone (no DINO weights)."""

import sys
import types

import pytest
import torch
from torch import nn

from spectramr.models.losses.dino_perceptual_loss import DINOv2PerceptualLoss


class _Block(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.lin = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.tanh(self.lin(x))


class _StubViT(nn.Module):
    """Mimics the timm ViT surface the loss reads: patch_embed.{img_size, proj} and 12 blocks."""

    def __init__(self) -> None:
        super().__init__()
        self.patch_embed = nn.Module()
        self.patch_embed.img_size = (28, 28)
        self.patch_embed.proj = nn.Conv2d(3, 8, kernel_size=14, stride=14)
        self.blocks = nn.ModuleList(_Block(8) for _ in range(12))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
        for block in self.blocks:
            tokens = block(tokens)
        return tokens.mean(dim=1)


@pytest.fixture
def stub_timm(monkeypatch):
    def create_model(name, pretrained=True, num_classes=0):
        torch.manual_seed(0)
        return _StubViT()

    monkeypatch.setitem(sys.modules, "timm", types.SimpleNamespace(create_model=create_model))


def test_base_default_layers_are_valid_block_indices(stub_timm):
    loss = DINOv2PerceptualLoss(use_pretrained=False)
    assert loss.layers == [3, 7, 11]
    assert len(loss.hooks) == 3


@pytest.mark.parametrize("layers", [[4, 8, 12], [-1], []])
def test_out_of_range_layer_raises(stub_timm, layers):
    with pytest.raises(ValueError, match="block indices"):
        DINOv2PerceptualLoss(use_pretrained=False, layers=layers)


def test_validate_layer_indices_names_the_bad_index():
    from spectramr.models.losses.dino_perceptual_loss import _validate_layer_indices

    assert _validate_layer_indices([0, 11], 12) == [0, 11]
    with pytest.raises(ValueError, match=r"out of range: \[12\]"):
        _validate_layer_indices([4, 8, 12], 12)


def test_spatial_compares_tokens_not_pooled_features(stub_timm):
    torch.manual_seed(1)
    pred, target = torch.rand(2, 1, 28, 28), torch.rand(2, 1, 28, 28)
    pooled = DINOv2PerceptualLoss(use_pretrained=False, spatial=False)(pred, target)
    spatial = DINOv2PerceptualLoss(use_pretrained=False, spatial=True)(pred, target)
    assert torch.isfinite(spatial)
    # Per-token MSE bounds the MSE of the token means from above (Jensen).
    assert spatial > pooled


def test_gray_projection_matches_the_rgb_projection_of_a_gray_image(stub_timm):
    gray = DINOv2PerceptualLoss(use_pretrained=False).dino_model.patch_embed.proj
    torch.manual_seed(0)
    rgb = _StubViT().patch_embed.proj
    x = torch.rand(1, 1, 28, 28)
    assert torch.allclose(gray(x), rgb(x.expand(-1, 3, -1, -1)), atol=1e-5)  # ty: ignore[not-callable]
