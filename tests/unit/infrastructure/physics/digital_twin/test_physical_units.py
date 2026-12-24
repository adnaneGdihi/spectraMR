"""The twin's motion knobs in millimetres and its chemical shift in Hz."""

from __future__ import annotations

import logging
import math

import pytest
import torch
from pydantic import ValidationError

from spectramr.config.schemas.physics import DigitalTwinConfig
from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator
from spectramr.infrastructure.physics.digital_twin.voxel_spacing import resolve_voxel_spacing

_ACQ = {"readout_bw_hz_per_px": 200.0, "sequence": "spin_echo"}


@pytest.mark.parametrize(
    "old, new",
    [
        ("max_translation", "max_translation_mm"),
        ("motion_amplitude", "motion_amplitude_mm"),
        ("chemical_shift_pixels", "chemical_shift_hz"),
    ],
)
def test_the_pixel_keys_are_refused_naming_the_new_key(old, new):
    with pytest.raises(ValidationError, match=new):
        DigitalTwinConfig(**{old: 3.0})


def test_spacing_source_and_value_must_agree():
    with pytest.raises(ValidationError, match="needs voxel_spacing_mm"):
        DigitalTwinConfig(voxel_spacing_source="declared")
    with pytest.raises(ValidationError, match="voxel_spacing_source"):
        DigitalTwinConfig(voxel_spacing_mm=(1.0, 1.0))
    DigitalTwinConfig(voxel_spacing_source="declared", voxel_spacing_mm=(0.9, 1.1))


def test_declared_spacing_converts_mm_to_pixels():
    cfg = DigitalTwinConfig(
        max_translation_mm=6.0,
        motion_amplitude_mm=3.0,
        voxel_spacing_source="declared",
        voxel_spacing_mm=(2.0, 2.0),
    )
    sim = DigitalTwinSimulator.from_config(cfg, (16, 16))
    assert (sim.max_translation, sim.motion_amplitude, sim.fov_source) == (3.0, 1.5, "declared")


def test_header_stamp_is_used_and_recorded():
    sim = DigitalTwinSimulator.from_config(DigitalTwinConfig(max_translation_mm=4.0), (16, 16))
    sim.use_acquisition(voxel_spacing_mm=(0.5, 0.5))
    rec = sim.realised_levels()["voxel_spacing"]
    assert sim.max_translation == 8.0
    assert rec["fov_source"] == "header" and rec["voxel_spacing_mm"] == [0.5, 0.5]


def test_no_header_falls_back_to_1mm_loudly_and_is_stamped(caplog):
    with caplog.at_level(logging.WARNING):
        sim = DigitalTwinSimulator.from_config(
            DigitalTwinConfig(max_translation_mm=7.0), (16, 16), arm_name="arm_warns_x"
        )
        assert "default 1.0 mm" not in caplog.text  # construction reads no batch
        sim(torch.ones(1, 1, 16, 16, dtype=torch.complex64), degradation_only=True, seed=0)
    assert "arm_warns_x" in caplog.text and "default 1.0 mm" in caplog.text
    assert sim.max_translation == 7.0
    assert sim.realised_levels()["voxel_spacing"]["fov_source"] == "default_1mm"


def test_unknown_source_raises():
    with pytest.raises(ValueError, match="'header' or 'declared'"):
        resolve_voxel_spacing("guess", None, None)


def test_default_chemical_shift_is_the_old_pixel_shift_at_256():
    sim = DigitalTwinSimulator.from_config(DigitalTwinConfig(), (256, 256))
    assert sim.chemical_shift_pixels == pytest.approx(3.0)
    # At another matrix the same Hz is another number of pixels.
    assert DigitalTwinSimulator.from_config(
        DigitalTwinConfig(), (128, 128)
    ).chemical_shift_pixels == pytest.approx(1.5)


def _blob(n: int) -> torch.Tensor:
    ax = torch.arange(n, dtype=torch.float32) - n / 2
    r2 = ax[:, None] ** 2 + ax[None, :] ** 2
    return torch.exp(-r2 / (2 * (n / 12) ** 2))[None, None].to(torch.complex64)


def _b0_shift_mm(n: int, native: int, fov_mm: float, profile: bool) -> float:
    """Centroid shift (mm) of a blob under a fixed 200 Hz B0 field, at matrix ``n``."""
    kw = {"acquisition": _ACQ} if profile else {"b0_dwell_time": 1.0 / (200.0 * native)}
    cfg = DigitalTwinConfig(
        enable_b0_distortion=True, b0_strength=1.0, snr_min=60.0, snr_max=60.0, **kw
    )
    sim = DigitalTwinSimulator.from_config(cfg, (n, n), field_strength_t=3.0)
    sim.use_acquisition(native_matrix=(native, native))
    field = torch.full((1, 1, n, n), 200.0)
    out = sim(_blob(n), degradation_only=True, external_b0_field=field, seed=1)[0].abs()
    cols = torch.arange(n, dtype=torch.float32)
    centroid = lambda img: ((img.sum((0, 1, 2)) * cols).sum() / img.sum()).item()  # noqa: E731
    return abs(centroid(out) - centroid(_blob(n).abs())) * fov_mm / n


@pytest.mark.parametrize("profile", [True, False], ids=["profile", "dwell"])
def test_fixed_b0_shift_in_mm_is_the_same_at_native_and_truncated_matrix(profile):
    native = _b0_shift_mm(64, 64, 128.0, profile)
    truncated = _b0_shift_mm(32, 64, 128.0, profile)
    assert native == pytest.approx(2.0, rel=0.05)  # 200 Hz / 200 Hz-per-px = 1 px of 2 mm
    assert truncated == pytest.approx(native, rel=0.05)


def test_profile_dwell_follows_the_native_readout_length():
    cfg = DigitalTwinConfig(acquisition=_ACQ)
    sim = DigitalTwinSimulator.from_config(cfg, (32, 32), field_strength_t=3.0)
    assert sim.readout_dwell_s == pytest.approx(1.0 / (200.0 * 32))
    sim.use_acquisition(native_matrix=(64, 64))
    assert sim.readout_dwell_s == pytest.approx(1.0 / (200.0 * 64))
    assert sim.chemical_shift_pixels == pytest.approx(
        sim.scanner_profile.chemical_shift_max_px() * 32 / 64
    )


def test_realised_provenance_survives_json():
    import json

    sim = DigitalTwinSimulator.from_config(DigitalTwinConfig(), (16, 16))
    json.dumps(sim.realised_levels()["voxel_spacing"])
    assert math.isclose(sim.realised_levels()["voxel_spacing"]["max_translation_mm"], 5.0)


def test_stamped_batches_never_warn_and_an_unstamped_one_does(caplog):
    with caplog.at_level(logging.WARNING):
        sim = DigitalTwinSimulator(im_size=(16, 16), arm_name="arm_stamped_y")
        sim.use_acquisition(voxel_spacing_mm=(0.5, 0.5))
        sim(torch.ones(1, 1, 16, 16, dtype=torch.complex64), degradation_only=True, seed=0)
        assert "default 1.0 mm" not in caplog.text
        sim.use_acquisition()
        sim(torch.ones(1, 1, 16, 16, dtype=torch.complex64), degradation_only=True, seed=0)
    assert "arm_stamped_y" in caplog.text and "default 1.0 mm" in caplog.text
