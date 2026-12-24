"""The score_mri builder: reachable from a cold import, declared capabilities, wrong seats refused."""

from __future__ import annotations

import dataclasses
import subprocess
import sys

import pytest

from spectramr.models.generators.backbone_builders import BackboneBuildContext
from spectramr.models.generators.backbone_capabilities import backbone_capabilities
from spectramr.models.generators.score_mri_backbone import ScoreMRIBackbone
from spectramr.models.generators.score_prior_backbone_builders import score_mri_seat_defects
from tests.unit.models.generators._node_support import build_flat

pytestmark = pytest.mark.unit

KNOBS = {
    "score_mri_sigma_min": 0.01,
    "score_mri_sigma_max": 5.0,
    "score_mri_num_steps": 2,
    "score_mri_snr": 0.16,
    "score_mri_corrector_steps": 1,
    "score_mri_dc_weight": 1.0,
    "score_mri_seed": 0,
    "score_mri_channel_mult": [1, 2],
}


def _ctx(**kw) -> BackboneBuildContext:
    return BackboneBuildContext(
        in_channels=16,
        out_channels=8,
        features=(8, 16),
        img_size=(16, 16),
        feature_domain="kspace",
        contrast_emb_dim=32,
        kspace_log_scaled=True,
        **kw,
    )


def _build(ctx: BackboneBuildContext):
    return build_flat("score_mri", (ctx, {**KNOBS, "depth": 3}))


def test_reachable_from_a_cold_import_of_the_registry_alone() -> None:
    """Registered is not reachable: a same-process test may have imported the module itself."""
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import spectramr.models.generators.backbone_builders as b;"
            "print('score_mri' in b.registered_backbone_names())",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip().splitlines()[-1] == "True"


def test_the_capabilities_are_declared_on_the_registration() -> None:
    caps = backbone_capabilities("score_mri")
    assert caps is not None
    assert (caps.reads_timestep, caps.reads_mask, caps.reads_contrast) == (False, True, False)
    assert caps.knob_defects is score_mri_seat_defects


def test_the_declared_seat_builds_with_the_arm_widths() -> None:
    model = _build(_ctx())
    assert isinstance(model, ScoreMRIBackbone)
    assert (model.width, model.time_dim, model.channel_mult) == (8, 32, (1, 2))


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"feature_domain": "image"}, "force_pure_kspace: true"),
        ({"contrast_emb_dim": None}, "time_embedding_dim"),
        ({"kspace_log_scaled": None}, "log1p-compressed"),
    ],
)
def test_a_wrong_seat_raises_at_build(change: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _build(dataclasses.replace(_ctx(), **change))


@pytest.mark.parametrize(
    ("seat", "match"),
    [
        ({"force_pure_kspace": False}, "force_pure_kspace: true"),
        ({"force_pure_kspace": True, "output_residual": "input"}, "output_residual"),
    ],
)
def test_the_seat_rules(seat: dict, match: str) -> None:
    assert score_mri_seat_defects({"force_pure_kspace": True, **KNOBS}) == []
    assert any(match in d for d in score_mri_seat_defects({**KNOBS, **seat}))


@pytest.mark.parametrize("weight", [0.0, 1.5, -1.0])
def test_the_physics_weight_must_be_in_the_score_priors_range(weight: float) -> None:
    seat = {"force_pure_kspace": True, "dc_weight": weight}
    assert any("physics.data_consistency.weight" in d for d in score_mri_seat_defects(seat))
    assert score_mri_seat_defects({"force_pure_kspace": True, "dc_weight": 0.5}) == []


def test_the_backbone_reads_the_physics_weight_from_the_context() -> None:
    assert _build(dataclasses.replace(_ctx(), dc_weight=0.25)).dc_weight == 0.25
    with pytest.raises(ValueError, match="in \\(0, 1\\]"):
        _build(dataclasses.replace(_ctx(), dc_weight=2.0))
