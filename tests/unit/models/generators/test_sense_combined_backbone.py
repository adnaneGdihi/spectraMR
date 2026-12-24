"""The coil-agnostic SENSE seat: one parameter tree for any coil count, equivariant in coil order."""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch

from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.models.blocks.attention_domains import complex_to_interleaved, interleaved_to_complex
from spectramr.models.generators import sense_combined_backbone as scb
from spectramr.models.generators.backbone_builders import BackboneBuildContext, build_backbone
from spectramr.models.generators.backbone_capabilities import backbone_capabilities
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.refusals import (
    backbone_kwargs_defects,
)

H = 16
#: A nested 1-D line cascade with an always-acquired centre: the acquisition the anchor needs.
LINE_ACQUISITION = {
    "acceleration_type": "density_nested",
    "mask_direction": "phase",
    "phase_encode_axis": -1,
    "max_acceleration": 4.0,
    "center_fraction": 0.25,
}
SEAT = {
    "backbone": {"type": "sense_combined_unet"},
    "force_pure_kspace": False,
    "condition_with_smaps": False,
    "kspace_geometry_planes": [],
    **LINE_ACQUISITION,
}


def _core() -> torch.Tensor:
    core = torch.zeros(1, 1, H, H)
    core[..., 7:10] = 1  # a centred band of lines around DC column 8
    return core


def _problem(coils: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Complex coil images ``[1, C, H, H]`` and maps whose phase is referenced to coil 0."""
    g = torch.Generator().manual_seed(seed)
    images = torch.randn(1, coils, H, H, dtype=torch.complex64, generator=g)
    maps = torch.randn(1, coils, H, H, dtype=torch.complex64, generator=g)
    return images, maps


def _coil0_referenced(maps: torch.Tensor) -> torch.Tensor:
    # What an estimator that fixes the phase on its first coil returns: coil-order dependent.
    return maps * torch.exp(-1j * torch.angle(maps[:, :1]))


def _backbone(width: int = 8) -> scb.SenseCombinedBackbone:
    torch.manual_seed(0)
    ctx = BackboneBuildContext(
        in_channels=width,
        out_channels=width,
        features=(8, 16),
        img_size=(H, H),
        feature_domain="image",
        time_embedding_dim=16,
    )
    return build_backbone("sense_combined_unet", ctx).eval()


def _run(net, images: torch.Tensor, maps: torch.Tensor) -> torch.Tensor:
    anchor = fft2c(images) * _core()
    with torch.no_grad():
        out = net(
            complex_to_interleaved(images),
            torch.tensor([3]),
            smaps=maps,
            anchor_kspace=anchor,
            max_timesteps=8.0,
        )
    return interleaved_to_complex(out)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm())


def test_reachable_from_a_cold_import_of_the_generator_module() -> None:
    """Registered is not reachable: a same-process test may have imported the module itself."""
    code = (
        "import spectramr.models.generators.kspace_cold_diffusion_generator;"
        "from spectramr.models.generators.backbone_builders import registered_backbone_names as n;"
        "from spectramr.models.generators.backbone_capabilities import backbone_capabilities as c;"
        "print('sense_combined_unet' in n(), c('sense_combined_unet').coil_agnostic)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "True True"


def test_the_registration_declares_the_capabilities() -> None:
    caps = backbone_capabilities("sense_combined_unet")
    declared = (
        caps.coil_agnostic,
        caps.reads_coil_maps,
        caps.reads_measurement,
        caps.reads_timestep,
    )
    assert declared == (True, True, True, True)


@pytest.mark.parametrize("coils", [4, 8, 15])
def test_one_built_model_runs_every_coil_count(coils: int) -> None:
    net = _backbone(8)
    names = [n for n, _ in net.named_modules()]
    images, maps = _problem(coils)
    assert _run(net, images, maps).shape == images.shape
    assert [n for n, _ in net.named_modules()] == names


def test_a_coil_permutation_permutes_the_output() -> None:
    net = _backbone()
    images, maps = _problem(8)
    perm = torch.tensor([3, 0, 7, 5, 1, 6, 2, 4])
    base = _run(net, images, _coil0_referenced(maps))
    permuted = _run(net, images[:, perm], _coil0_referenced(maps[:, perm]))
    assert _rel(permuted, base[:, perm]) < 1e-5


def test_without_the_anchor_the_permutation_changes_the_output(monkeypatch) -> None:
    """PLANTED: the map phase an estimator leaves free follows coil order (spec 2.5: 87 %)."""
    monkeypatch.setattr(scb, "anchor_map_phase", lambda maps, acs: maps)
    net = _backbone()
    images, maps = _problem(8)
    perm = torch.tensor([3, 0, 7, 5, 1, 6, 2, 4])
    base = _run(net, images, _coil0_referenced(maps))
    permuted = _run(net, images[:, perm], _coil0_referenced(maps[:, perm]))
    assert _rel(permuted, base[:, perm]) > 0.1


def test_a_unitary_coil_mixing_mixes_the_output() -> None:
    net = _backbone()
    images, maps = _problem(4)
    g = torch.Generator().manual_seed(1)
    u, _ = torch.linalg.qr(torch.randn(4, 4, dtype=torch.complex64, generator=g))
    mix = lambda t: torch.einsum("dc,bchw->bdhw", u, t)  # noqa: E731
    base = _run(net, images, maps)
    assert _rel(_run(net, mix(images), mix(maps)), mix(base)) < 1e-5


def test_a_zeroed_coil_with_a_zeroed_map_is_a_removed_coil() -> None:
    net = _backbone()
    images, maps = _problem(4)
    pad = torch.zeros(1, 11, H, H, dtype=torch.complex64)
    out4 = _run(net, images, maps)
    out15 = _run(net, torch.cat([images, pad], 1), torch.cat([maps, pad], 1))
    assert _rel(out15[:, :4], out4) < 1e-5
    assert out15[:, 4:].abs().max() == 0


def test_missing_maps_or_reference_raise() -> None:
    net = _backbone()
    images, maps = _problem(4)
    anchor = fft2c(images) * _core()
    with pytest.raises(ValueError, match="measured ACS reference"):
        net(complex_to_interleaved(images), torch.tensor([1]), anchor_kspace=anchor)
    with pytest.raises(ValueError, match="measured ACS reference"):
        net(complex_to_interleaved(images), torch.tensor([1]), smaps=maps)


def test_checkpointing_reaches_the_inner_network() -> None:
    net = _backbone()
    net.set_grad_checkpointing(True)
    assert net.inner._checkpointing_active() is net.inner.training


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"feature_domain": "kspace"}, "force_pure_kspace: false"),
        ({"in_channels": 16}, "condition_with_smaps: false"),
        ({"time_embedding_dim": None}, "time_embedding_dim"),
        ({"reference_channels": 4}, "reference"),
    ],
)
def test_a_wrong_build_context_raises(change: dict, match: str) -> None:
    base = {"in_channels": 8, "out_channels": 8, "features": (8,), "img_size": (H, H)}
    ctx = BackboneBuildContext(
        **{"feature_domain": "image", "time_embedding_dim": 16, **base, **change}
    )
    with pytest.raises(ValueError, match=match):
        build_backbone("sense_combined_unet", ctx)


def test_the_declared_seat_has_no_defects() -> None:
    assert backbone_kwargs_defects({**SEAT, "attention_type": "none"}) == []


def test_an_undeclared_acquisition_is_the_point_pattern_default_and_refused() -> None:
    kw = {k: v for k, v in SEAT.items() if k not in LINE_ACQUISITION}
    assert any("line mask" in d for d in backbone_kwargs_defects(kw))


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"force_pure_kspace": True}, "force_pure_kspace: false"),
        ({"condition_with_smaps": True}, "condition_with_smaps: false"),
        ({"condition_with_smaps": None}, "condition_with_smaps: false"),
        ({"kspace_geometry_planes": None}, "kspace_geometry_planes"),
        ({"kspace_geometry_planes": ["radius"]}, "kspace_geometry_planes"),
        ({"output_residual": "input"}, "output_residual"),
        ({"num_physical_coils": 4}, "fixed coil count"),
        ({"legacy_rep_fusion": True}, "fixed coil count"),
        ({"radial_band_gain_bands": 4}, "radial-band"),
        ({"kspace_feature_norm": "rms"}, "kspace_feature_norm"),
        ({"num_repetitions": 18}, "num_repetitions"),
        ({"use_dc": False}, "Enable DC"),
        ({"use_dc": True, "dc_method": "none"}, "Enable DC"),
        ({"acceleration_type": "variable_density"}, "line mask"),
        ({"acceleration_type": "poisson_disk"}, "line mask"),
        ({"center_fraction": 0.0}, "center_fraction"),
        ({"min_center_fraction": 0.0}, "min_center_fraction"),
        ({"acceleration_config": {"allow_non_acquirable_mask": True}}, "allow_non_acquirable_mask"),
        ({"acceleration_type": "uniform_cartesian"}, "enforce_nested: false"),
        (
            {"acceleration_type": "uniform_cartesian", "enforce_nested": True},
            "no guaranteed ACS core",
        ),
        (
            {"acceleration_type": "variable_density_1d", "enforce_nested": True},
            "no guaranteed ACS core",
        ),
        ({"mask_direction": None}, "mask_direction"),
        ({"acceleration_type": "equispaced"}, "enforce_nested: false"),
        ({"acceleration_type": "variable_density_1d"}, "enforce_nested: false"),
        (
            {
                "acceleration_type": "uniform_cartesian",
                "enforce_nested": True,
                "enable_dynamic_mask": True,
            },
            "enable_dynamic_mask",
        ),
    ],
)
def test_the_seat_refuses_each_fixed_count_or_inert_knob(change: dict, match: str) -> None:
    kw = {**SEAT, **change}
    if kw["condition_with_smaps"] is None:
        del kw["condition_with_smaps"]
    if kw["kspace_geometry_planes"] is None:
        del kw["kspace_geometry_planes"]
    assert any(match in d for d in backbone_kwargs_defects(kw)), backbone_kwargs_defects(kw)


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"enable_dynamic_mask": True},
    ],
)
def test_a_nested_line_acquisition_is_accepted(change: dict) -> None:
    """density_nested (the cohort's family) nests by construction; others need enforce_nested."""
    assert backbone_kwargs_defects({**SEAT, **change}) == []


def test_the_coil_agnostic_capability_is_read_from_the_config_set() -> None:
    """One owner: the registration takes coil_agnostic from COIL_AGNOSTIC_BACKBONES."""
    from spectramr.config.schemas.model import COIL_AGNOSTIC_BACKBONES
    from spectramr.models.generators.backbone_capabilities import BACKBONE_CAPABILITIES

    declared = {n for n, caps in BACKBONE_CAPABILITIES.items() if caps.coil_agnostic}
    assert declared == set(COIL_AGNOSTIC_BACKBONES)
