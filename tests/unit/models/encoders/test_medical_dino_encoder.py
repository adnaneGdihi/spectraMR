"""The one-channel patch projection sees what the pretrained RGB one saw for a gray image."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from spectramr.models.encoders.medical_dino_encoder import MedicalDINOv2Encoder


def test_gray_projection_matches_the_rgb_projection_of_a_gray_image(monkeypatch):
    timm = pytest.importorskip("timm")
    created = []
    real_create = timm.create_model

    def spy(*args, **kwargs):
        model = real_create(*args, **kwargs)
        created.append(model.patch_embed.proj)
        return model

    monkeypatch.setattr(timm, "create_model", spy)
    encoder = MedicalDINOv2Encoder(
        model_name="vit_small_patch14_dinov2", image_size=28, use_pretrained=False
    )
    rgb = created[0]
    gray = encoder.dino_model.patch_embed.proj  # ty: ignore[missing-union-attribute]
    assert isinstance(rgb, nn.Conv2d) and rgb is not gray
    x = torch.rand(1, 1, 28, 28)
    assert torch.allclose(gray(x), rgb(x.expand(-1, 3, -1, -1)), atol=1e-5)  # ty: ignore[not-callable]
