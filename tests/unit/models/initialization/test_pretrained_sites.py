"""Weights a constructor loads or copies from a pretrained source survive every scheme."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from spectramr.config.schemas.initialization import InitializationConfigSchema
from spectramr.models.initialization import init_protection
from spectramr.models.initialization.initializer import initialize_weights

XAVIER = InitializationConfigSchema(scheme="xavier_uniform", nonlinearity="linear")
PRETRAINED = ("pretrained weights", None)


def _tiny_unet() -> nn.Module:
    diffusers = pytest.importorskip("diffusers")
    return diffusers.UNet2DConditionModel(
        sample_size=16,
        in_channels=4,
        out_channels=4,
        block_out_channels=(32, 64),
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        cross_attention_dim=32,
        layers_per_block=1,
        attention_head_dim=8,
        norm_num_groups=8,
    )


@pytest.mark.parametrize("freeze", [True, False])
@pytest.mark.parametrize("bias", ["zeros", "keep"])
def test_sd_adapter_backbone_and_resized_convs_are_never_overwritten(
    freeze: bool, bias: str
) -> None:
    from spectramr.models.generators.pretrained_sd_adapter import PretrainedSDAdapterGenerator

    torch.manual_seed(0)
    gen = PretrainedSDAdapterGenerator(
        in_channels=2,
        out_channels=1,
        adapter_type="concat",
        freeze_backbone=freeze,
        unet=_tiny_unet(),
    )
    assert init_protection(gen.unet) == PRETRAINED
    before = {n: p.detach().clone() for n, p in gen.named_parameters()}
    cfg = InitializationConfigSchema(**{**XAVIER.model_dump(), "bias": bias})
    with pytest.raises(ValueError, match="re-initialised nothing on PretrainedSDAdapterGenerator"):
        initialize_weights(gen, cfg, seed=1)
    assert all(torch.equal(p, before[n]) for n, p in gen.named_parameters())


def test_sd_adapter_marks_its_controlnet() -> None:
    from spectramr.models.generators.pretrained_sd_adapter import PretrainedSDAdapterGenerator

    gen = PretrainedSDAdapterGenerator(in_channels=2, out_channels=1, unet=_tiny_unet())
    assert init_protection(gen.controlnet) == PRETRAINED


def test_sd_vae_adapter_marks_the_vae_trainable_or_not() -> None:
    from spectramr.models.generators.pretrained_vae_adapter import PretrainedSDVAEAdapter

    vae = nn.Conv2d(4, 4, 1)
    vae.config = SimpleNamespace(latent_channels=4, scaling_factor=0.18, block_out_channels=(4,))
    adapter = PretrainedSDVAEAdapter(freeze=False, vae=vae)
    assert init_protection(adapter.vae) == PRETRAINED


def test_frozen_backbone_adapter_marks_a_loaded_backbone_only(tmp_path: Path) -> None:
    from spectramr.models.blocks.frozen_backbone_adapter import FrozenBackboneAdapter

    state = nn.Linear(4, 4).state_dict()
    torch.save(state, tmp_path / "b.pt")
    loaded = FrozenBackboneAdapter(
        nn.Linear(4, 4), nn.Linear(4, 4), checkpoint_uri=tmp_path / "b.pt", freeze=False
    )
    fresh = FrozenBackboneAdapter(nn.Linear(4, 4), nn.Linear(4, 4), freeze=False)
    assert init_protection(loaded.backbone) == PRETRAINED
    assert init_protection(fresh.backbone) is None
    held = loaded.backbone.weight.detach().clone()
    initialize_weights(loaded, XAVIER, seed=1)
    assert torch.equal(loaded.backbone.weight, held)


def test_hf_and_moco_encoders_mark_what_they_load() -> None:
    from spectramr.models.encoders.hf_ssl_encoders import (
        HuggingFaceVisionEncoder,
        MocoV3VitSmallEncoder,
    )

    hf = HuggingFaceVisionEncoder(
        model_name="stub",
        model_loader=lambda *a, **k: nn.Linear(4, 4),
        processor_loader=lambda *a, **k: None,
    )
    assert init_protection(hf.model) == PRETRAINED
    for pretrained in (True, False):
        moco = MocoV3VitSmallEncoder(pretrained=pretrained, loader=lambda *a, **k: nn.Linear(4, 4))
        assert (init_protection(moco.model) == PRETRAINED) is pretrained
