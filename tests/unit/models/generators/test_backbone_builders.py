"""The backbone registry ``FourierBridgeNetwork`` dispatches through (non-negotiable 6).
"""

from __future__ import annotations

import dataclasses

import pytest
import torch
import torch.nn as nn

from spectramr.config.schemas.child_node import MIGRATED_BACKBONES
from spectramr.models.generators.backbone_builders import (
    BACKBONE_BUILDERS,
    BackboneBuildContext,
    build_backbone,
    register_backbone,
    registered_backbone_names,
)
from spectramr.models.generators.kspace_line_tokens import LINE_BACKBONES
from tests.unit.models.generators._node_support import build_flat

NEW = ["dit", "uvit", "hat", "diffit"]
BRIDGE_BUILT = {
    "complex_unet", "unet", "swin_diff_rec", "diff_varnet", "swin_diff_rec_kan", "diff_varnet_kan",
    "nafnet", "vision_mamba", "vision_transformer", "swin_transformer",
    "restormer", "swinir",
}  # fmt: skip


_FLAT = {"depth": 3, "patch_size": 4, "window_size": 8}


def _ctx(domain: str = "kspace", **fields) -> BackboneBuildContext:
    return BackboneBuildContext(
        in_channels=8,
        out_channels=8,
        features=(64, 128),
        img_size=(32, 32),
        feature_domain=domain,
        kspace_log_scaled=False,
        **fields,
    )


@pytest.mark.parametrize("name", NEW)
def test_every_new_backbone_is_reachable_by_name(name: str) -> None:
    assert name in registered_backbone_names()
    assert isinstance(build_backbone(name, _ctx()), nn.Module)


@pytest.mark.parametrize("name", NEW)
@pytest.mark.parametrize("domain", ["kspace", "image"])
def test_the_declared_domain_reaches_the_built_module(name: str, domain: str) -> None:
    """A builder that dropped ``feature_domain`` would leave every arm on the
    stem's default and the knob would be inert (pitfall 15)."""
    assert build_backbone(name, _ctx(domain)).feature_domain == domain


@pytest.mark.parametrize("name", NEW)
def test_the_built_module_round_trips_the_field(name: str) -> None:
    net = build_backbone(name, _ctx())
    out = net(torch.randn(2, 8, 32, 32), timesteps=torch.zeros(2))
    assert out.shape == (2, 8, 32, 32)


def test_an_unknown_name_raises_and_lists_what_is_reachable() -> None:
    """The message this replaced was hand-written and had already drifted off
    the branches beside it."""
    with pytest.raises(ValueError, match="Unknown backbone_type") as exc:
        build_backbone("definitely_not_a_backbone", _ctx())
    message = str(exc.value)
    assert "complex_unet" in message
    for name in NEW:
        assert name in message


def test_registering_a_name_twice_raises() -> None:
    """Two builders for one name means the winner depends on import order."""
    with pytest.raises(ValueError, match="already registered"):
        register_backbone("dit")(lambda ctx: nn.Identity())


def test_head_count_is_derived_from_width_when_undeclared() -> None:
    """``base_channels`` is the arm's to choose, so a fixed default head count
    raises on every width it does not divide."""
    assert _ctx().derived_heads == 1
    wide = BackboneBuildContext(
        in_channels=8,
        out_channels=8,
        features=(384,),
        img_size=(32, 32),
        feature_domain="kspace",
    )
    assert wide.derived_heads == 6


def test_an_explicitly_indivisible_head_count_still_raises() -> None:
    """Deriving a default must not swallow an arm's own bad declaration."""
    with pytest.raises(ValueError, match="divide evenly"):
        build_backbone("dit", _ctx(), {"num_heads": 7})


def test_every_registered_builder_returns_a_module() -> None:
    for name in registered_backbone_names():
        # The former bridge branches read the bridge's UNetConfig and are built through it.
        if name in BRIDGE_BUILT:
            continue
        # reference_guided_unet fuses a reference in image space (and needs reference + target
        # channels); the line backbones are k-space only.
        # classical_sense has no defaults: its solver settings must be declared.
        own = {"classical_regularization": "none", "classical_num_iterations": 30}
        ctx = _ctx("kspace" if name in LINE_BACKBONES else "image")
        flat = {**_FLAT, **(own if name == "classical_sense" else {})}
        if name == "reference_guided_unet":
            ctx = dataclasses.replace(ctx, in_channels=12, reference_channels=4)
        # score_mri sits in the k-space seat, sizes its time embedding and has no defaults.
        if name == "score_mri":
            ctx, flat = _score_mri_ctx(), {**_FLAT, **_SCORE_MRI_KNOBS}
        # sense_combined_unet sizes its own time MLP and takes no prepended reference.
        if name == "sense_combined_unet":
            ctx = dataclasses.replace(_ctx("image"), time_embedding_dim=16)
        built = (
            build_flat(name, (ctx, flat)) if name in MIGRATED_BACKBONES else build_backbone(name, ctx)
        )
        assert isinstance(built, nn.Module)


_SCORE_MRI_KNOBS = {
    "score_mri_sigma_min": 0.01,
    "score_mri_sigma_max": 5.0,
    "score_mri_num_steps": 2,
    "score_mri_snr": 0.16,
    "score_mri_corrector_steps": 1,
    "score_mri_dc_weight": 1.0,
    "score_mri_seed": 0,
    "score_mri_channel_mult": [1, 2],
}


def _score_mri_ctx() -> BackboneBuildContext:
    return _ctx("kspace", contrast_emb_dim=32)


def test_contrast_emb_dim_defaults_to_none_and_does_not_disturb_existing_arms() -> None:
    """New field, default value: every pre-existing ``_ctx()`` call is unaffected."""
    assert _ctx().contrast_emb_dim is None


@pytest.mark.parametrize("name", NEW)
def test_contrast_emb_dim_reaches_every_new_backbone(name: str) -> None:
    """Finding 27/31: ``FourierBridgeNetwork`` builds the contrast embedding at
    ``time_embedding_dim`` width, which never enters ``backbone_kwargs`` --
    so a builder that needs to size a contrast projection reads it from the
    context's dedicated field, not from the arm's params. All four backbones
    share one owner for this reconciliation (non-negotiable 17), so this is
    parametrized across them rather than pinned to ``dit`` alone."""
    ctx = BackboneBuildContext(
        in_channels=8,
        out_channels=8,
        features=(64, 128),
        img_size=(32, 32),
        feature_domain="kspace",
        contrast_emb_dim=256,
        kspace_log_scaled=False,
    )
    net = build_backbone(name, ctx)
    assert net.contrast_proj is not None
    assert net.contrast_proj.in_features == 256


def test_reference_guided_unet_builds_in_image_space_with_a_reference() -> None:
    ctx = BackboneBuildContext(
        in_channels=24,
        out_channels=8,
        features=(16, 32),
        img_size=(16, 16),
        feature_domain="image",
        reference_channels=8,
    )
    net = build_backbone("reference_guided_unet", ctx, {"depth": 2})
    assert net(torch.randn(1, 24, 16, 16), timesteps=torch.zeros(1)).shape == (1, 8, 16, 16)


@pytest.mark.parametrize(
    ("domain", "reference_channels", "match"),
    [
        ("kspace", 8, "force_pure_kspace"),
        ("image", 0, "reference_channels"),
    ],
    ids=["k-space-domain", "no-reference"],
)
def test_reference_guided_unet_refuses_what_it_cannot_honour(domain, reference_channels, match) -> None:
    ctx = BackboneBuildContext(
        in_channels=24,
        out_channels=8,
        features=(16, 32),
        img_size=(16, 16),
        feature_domain=domain,
        reference_channels=reference_channels,
    )
    with pytest.raises(ValueError, match=match):
        build_backbone("reference_guided_unet", ctx)


@pytest.mark.parametrize("name", NEW)
def test_a_kspace_stem_refuses_an_undeclared_log_scaling(name: str) -> None:
    """PLANTED: a stem that guessed would ifft2c a log1p-compressed spectrum."""
    ctx = dataclasses.replace(_ctx(), kspace_log_scaled=None)
    with pytest.raises(ValueError, match="kspace_log_scaled"):
        build_backbone(name, ctx)


@pytest.mark.parametrize("name", NEW)
def test_a_log_scaled_kspace_context_reaches_the_stem(name: str) -> None:
    net = build_backbone(name, dataclasses.replace(_ctx(), kspace_log_scaled=True, kspace_channels=6))
    assert getattr(net, "stem", net).lift.log_scaled_channels == 6


def test_an_image_domain_stem_needs_no_log_scaling_declaration() -> None:
    """The bridge decompresses before its entry ifft2c, so an image-domain stem sees linear data."""
    net = build_backbone("dit", dataclasses.replace(_ctx("image"), kspace_log_scaled=None))
    assert net.stem.lift.log_scaled_channels == 0


@pytest.mark.parametrize("name", NEW)
def test_a_log_scaled_stem_refuses_an_undeclared_compressed_width(name: str) -> None:
    """PLANTED: falling back to in_channels would decompress S-map and geometry channels too."""
    ctx = dataclasses.replace(_ctx(), kspace_log_scaled=True, kspace_channels=None)
    with pytest.raises(ValueError, match="kspace_channels"):
        build_backbone(name, ctx)


@pytest.mark.parametrize("name", NEW)
def test_the_geometry_width_reaches_the_lift(name: str) -> None:
    """PLANTED: a stem that did not know the width would inverse-FFT the coordinate planes."""
    net = build_backbone(name, dataclasses.replace(_ctx(), geometry_channels=4))
    lift = getattr(net, "stem", net).lift
    assert (lift.geometry_channels, lift.field_channels) == (4, 4)


def test_a_backbone_with_a_params_model_is_built_from_validated_params() -> None:
    from pydantic import BaseModel, ConfigDict

    from spectramr.models.generators import backbone_builders as bb

    class PlantedParams(BaseModel):
        model_config = ConfigDict(extra="forbid")
        width: int = 3

    seen = {}

    @bb.register_backbone("planted_node_backbone", params=PlantedParams)
    def _build(ctx, params):
        seen["width"] = params.width
        return nn.Identity()

    try:
        assert isinstance(bb.build_backbone("planted_node_backbone", _ctx(), {"width": 5}), nn.Identity)
        assert seen["width"] == 5
        with pytest.raises(ValueError):
            bb.build_backbone("planted_node_backbone", _ctx(), {"nope": 1})
    finally:
        bb.BACKBONE_BUILDERS.pop("planted_node_backbone", None)
        bb.BACKBONE_PARAMS.pop("planted_node_backbone", None)
        from spectramr.models.generators.backbone_capabilities import BACKBONE_CAPABILITIES

        BACKBONE_CAPABILITIES.pop("planted_node_backbone", None)


def test_a_swin_node_passes_its_params_under_the_class_names() -> None:
    from spectramr.models.generators.backbone_params import SwinIRParams
    from spectramr.models.generators.chain_transformer_builders import _declared

    declared = _declared(SwinIRParams(dropout=0.1, depths=[2, 2], upscale=1), dropout="drop_rate")
    assert declared == {"drop_rate": 0.1, "depths": [2, 2], "upscale": 1}
