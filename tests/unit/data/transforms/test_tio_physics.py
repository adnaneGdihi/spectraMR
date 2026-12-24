"""Tests for the transversal DigitalTwinDegradation data transform.

Mirrors the accelerator (PhysicsInformedMasking) but applies the digital-twin
corruption in the data pipeline so any experiment can opt in. Pins: it
produces a corrupted ``input`` and a preserved clean ``target``, shape is
preserved, and the round-trip is k-space→image→k-space.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
tio = pytest.importorskip("spectramr.data.plane")

from spectramr.config.schemas.physics import DigitalTwinConfig  # noqa: E402
from spectramr.data.plane.project.digital_twin_degradation import DigitalTwinDegradation  # noqa: E402
from spectramr.infrastructure.physics.digital_twin.simulator import (  # noqa: E402
    DigitalTwinSimulator,
)

pytestmark = pytest.mark.usefixtures("plane_draws")


def _subject(c: int = 2, w: int = 32, h: int = 32, d: int = 1) -> tio.Subject:
    torch.manual_seed(0)
    return tio.Subject(
        kspace=tio.ScalarImage(tensor=torch.randn(c, w, h, d)), file_id="f0", slice_index=0
    )


def _sim(**kw) -> DigitalTwinSimulator:
    cfg = DigitalTwinConfig(enable_b0=False, enable_b1=False, **kw)
    return DigitalTwinSimulator.from_config(cfg, (32, 32))


def test_produces_corrupted_input_and_clean_target() -> None:
    subj = _subject()
    raw = subj["kspace"].data.clone()
    out = DigitalTwinDegradation(
        _sim(enable_motion=True, motion_severity=3.0), degradation_only=True, pe_axis="W", run_seed=0
    )(subj)

    assert {"input", "target"} <= set(out.keys())
    inp, tgt = out["input"].data, out["target"].data
    assert inp.shape == raw.shape  # shape preserved
    assert not torch.allclose(inp, tgt, atol=1e-4)  # corruption applied
    assert torch.allclose(tgt, raw, atol=1e-6)  # clean target preserved


def test_higher_severity_corrupts_more() -> None:
    """``enable_motion`` must be ON, or this asserts nothing about severity.

    Its default flipped to False on 2026-08-03 and these two tests kept passing
    ``motion_severity`` into a disabled branch. Measured: with motion off, severity
    0.0 and 5.0 produce BYTE-IDENTICAL output, so the only difference the assertion
    could see was the ambient noise draw between the two calls — a coin flip, and
    the reason this test was red on dev. With motion on it separates 6/6 with a wide
    margin (0.95 vs 0.15 mean absolute change).
    """
    raw = _subject()["kspace"].data
    mild = DigitalTwinDegradation(
        _sim(enable_motion=True, motion_severity=0.0), degradation_only=True, pe_axis="W", run_seed=0
    )(tio.Subject(kspace=tio.ScalarImage(tensor=raw.clone()), file_id="f0"))["input"].data
    severe = DigitalTwinDegradation(
        _sim(enable_motion=True, motion_severity=5.0), degradation_only=True, pe_axis="W", run_seed=0
    )(tio.Subject(kspace=tio.ScalarImage(tensor=raw.clone()), file_id="f0"))["input"].data
    assert (severe - raw).abs().mean() > (mild - raw).abs().mean()


def test_odd_channels_rejected() -> None:
    subj = tio.Subject(kspace=tio.ScalarImage(tensor=torch.randn(3, 16, 16, 1)), file_id="f0")
    with pytest.raises(ValueError, match="even C"):
        DigitalTwinDegradation(_sim(), degradation_only=True, pe_axis="W")(subj)


def test_missing_acquisition_raises_rather_than_passing_clean_data_through() -> None:
    """Silence here trained an arm on clean data while the log said otherwise.

    One step earlier the transform builder logs "[PHYSICS] Injecting transversal
    DigitalTwinDegradation" at INFO. This branch then returned the subject
    untouched at DEBUG, so at default verbosity the run REPORTED a degradation it
    never applied — pitfall #16 with a receipt. The message has to name what is
    missing and both ways out, because the arm author's mistake is a dataset_type
    that serves images, not a bug in the transform.
    """
    subj = tio.Subject(image=tio.ScalarImage(tensor=torch.randn(2, 16, 16, 1)))
    with pytest.raises(ValueError, match="no acquisition to corrupt"):
        DigitalTwinDegradation(_sim(), degradation_only=True, pe_axis="W")(subj)


def test_the_removed_source_domain_knob_cannot_come_back_silently() -> None:
    """``source_domain`` was accepted-but-broken and is gone.

    Its ``"image"`` value resolved its source from the k-space key anyway, so it
    meant "read k-space and pretend it is an image", and no caller ever passed it:
    the transform builder hardcoded the k-space route. What matters now is that
    passing it FAILS rather than being swallowed by ``**kwargs`` into an attribute
    nobody reads — which is how an unwired knob is born (pitfall #15).
    """
    with pytest.raises(TypeError, match="source_domain"):
        DigitalTwinDegradation(_sim(), pe_axis="W", source_domain="image")


def test_the_phase_encode_axis_is_declared_not_inferred() -> None:
    with pytest.raises(TypeError, match="pe_axis"):
        DigitalTwinDegradation(_sim(), degradation_only=True)
    with pytest.raises(ValueError, match="pe_axis"):
        DigitalTwinDegradation(_sim(), pe_axis="D")


def test_the_phase_encode_axis_is_stamped() -> None:
    assert DigitalTwinDegradation(_sim(), pe_axis="W").applied_record()["pe_axis"] == "W"


def test_the_snr_convention_is_stamped() -> None:
    record = DigitalTwinDegradation(_sim(), pe_axis="W").applied_record()
    assert record["snr_convention"] == "power_db"


def _twin(im_size, acquisition=None, **kw) -> DigitalTwinSimulator:
    cfg = DigitalTwinConfig(
        enable_motion=False, enable_b0=False, acquisition=acquisition, **kw
    )
    return DigitalTwinSimulator.from_config(cfg, im_size, field_strength_t=3.0)


def _complex_canonical(raw: torch.Tensor) -> torch.Tensor:
    from spectramr.data.plane_spec.pe_layout import tio_to_canonical
    from spectramr.infrastructure.physics.fft_ops import ifft2c

    c, w, h, d = raw.shape
    k = torch.view_as_complex(raw.view(c // 2, 2, w, h, d).permute(0, 2, 3, 4, 1).contiguous())
    return ifft2c(tio_to_canonical(k, "W"))












# --- PhysicsInformedMasking: the measurement travels under its own key (#2324) ---


def _kspace_subject(c: int = 4, w: int = 32, h: int = 32, d: int = 1) -> tio.Subject:
    torch.manual_seed(1)
    return tio.Subject(
        kspace=tio.ScalarImage(tensor=torch.randn(c, w, h, d)), file_id="f0", slice_index=0
    )


def test_masking_writes_the_measurement_beside_the_input() -> None:
    from spectramr.data.plane.project.tio_physics import PhysicsInformedMasking
    from spectramr.data.plane_spec.coil_keys import MEASURED_KSPACE_KEY

    subject = _kspace_subject()
    full = subject["kspace"].data.clone()
    out = PhysicsInformedMasking(mask_direction="y", acceleration=4, center_fraction=0.08)(subject)

    measured = out[MEASURED_KSPACE_KEY].data
    assert torch.equal(measured, out["input"].data)
    assert (measured * (1 - out["mask"].data)).abs().max() == 0
    assert not torch.equal(measured, full), "the measurement is the fully sampled k-space"
    # `kspace` stays the reference; that is exactly why a resolver must not read it.
    assert torch.equal(out["kspace"].data, full)


def test_the_measurement_is_its_own_tensor() -> None:
    """A later in-place edit of `input` (normalisation, a registry transform) must not
    silently rewrite what data consistency is anchored to."""
    from spectramr.data.plane.project.tio_physics import PhysicsInformedMasking
    from spectramr.data.plane_spec.coil_keys import MEASURED_KSPACE_KEY

    out = PhysicsInformedMasking(mask_direction="y", acceleration=4, center_fraction=0.08)(_kspace_subject())
    out["input"].data.mul_(0)
    assert out[MEASURED_KSPACE_KEY].data.abs().sum() > 0




def test_an_unknown_mask_direction_is_refused() -> None:
    from spectramr.data.plane.project.tio_physics import PhysicsInformedMasking

    with pytest.raises(ValueError, match="mask_direction"):
        PhysicsInformedMasking(acceleration=4, mask_direction="diagonal")




def test_phase_without_a_declared_axis_is_refused() -> None:
    from spectramr.data.plane.project.tio_physics import PhysicsInformedMasking

    with pytest.raises(ValueError, match="phase_encode_axis"):
        PhysicsInformedMasking(acceleration=4, mask_direction="phase")


@pytest.mark.parametrize(("acceleration", "masks"), [(1, False), (1.0, False), (2.0, True), (4, True)])
def test_the_loader_masks_lines_only_above_base_one(acceleration, masks) -> None:
    """#1082: the audit and the transform builder share this one predicate."""
    from spectramr.config.schemas.loader_mask_rules import loader_masks_lines

    assert loader_masks_lines(acceleration) is masks


# --- PhysicsInformedMasking: declared R applies to the outer lines (#2382) ---


def _kspace_subject(width: int = 256, height: int = 8) -> tio.Subject:
    return tio.Subject(
        kspace=tio.ScalarImage(tensor=torch.randn(2, width, height, 1)), file_id="f0"
    )


def test_r4_at_256_lines_realises_3_241_and_the_subject_records_it() -> None:
    """The planted case from #2382: 20 ACS + 59 outer lines = 79, so R 3.241.

    Fails on the old transform, which stamped nothing on the subject.
    """
    from spectramr.data.plane.project.tio_physics import PhysicsInformedMasking
    from spectramr.data.subject_keys import REALISED_ACCELERATION_KEY

    masking = PhysicsInformedMasking(mask_direction="y", acceleration=4, center_fraction=0.08)
    out = masking(_kspace_subject())

    assert int(out["mask"].data[0, :, 0, 0].sum()) == 79
    recorded = float(out[REALISED_ACCELERATION_KEY])
    assert recorded == pytest.approx(256 / 79)
    assert round(recorded, 3) == 3.241
    assert masking.realised_acceleration(256, 8) == pytest.approx(recorded)








@pytest.mark.parametrize(
    ("direction", "pe_axis", "line_axis", "plane_dim", "lines_along"),
    [
        ("phase", -1, "x", "-1", "phase_encode"),
        ("phase", -2, "y", "-2", "phase_encode"),
        ("readout", -1, "y", "-2", "readout"),
        ("readout", -2, "x", "-1", "readout"),
    ],
)
def test_physics_masking_states_where_its_lines_run(
    direction, pe_axis, line_axis, plane_dim, lines_along
) -> None:
    """The applied record names the axis the lines vary along and whether it is phase-encode."""
    from spectramr.data.plane.project.tio_physics import PhysicsInformedMasking

    record = PhysicsInformedMasking(
        mask_direction=direction, phase_encode_axis=pe_axis
    ).applied_record()
    assert (record["line_axis"], record["line_axis_plane_dim"], record["lines_along"]) == (
        line_axis,
        plane_dim,
        lines_along,
    )


def test_physics_masking_with_no_direction_says_it_cannot_tell() -> None:
    """Planted: unset ``mask_direction`` keeps the first spatial axis and must not claim it is PE."""
    from spectramr.data.plane.project.tio_physics import PhysicsInformedMasking

    record = PhysicsInformedMasking(mask_direction="y").applied_record()
    assert record["line_axis"] == "y" and record["line_axis_plane_dim"] == "-2"
    assert record["lines_along"].startswith("undeclared")


def test_physics_masking_unset_direction_on_a_declared_axis_reports_the_mismatch() -> None:
    """PE on dim -1 (M4Raw) with the default first-axis lines: the lines run along the readout."""
    from spectramr.data.plane.project.tio_physics import PhysicsInformedMasking

    record = PhysicsInformedMasking(mask_direction="y", phase_encode_axis=-1).applied_record()
    assert record["lines_along"] == "readout"


def test_a_volume_3d_profile_is_refused_at_the_boundary() -> None:
    block = {"readout_bw_hz_per_px": 200.0, "sequence": "spin_echo", "mode": "volume_3d"}
    with pytest.raises(ValueError, match="multislice"):
        DigitalTwinDegradation(_twin((6, 8), acquisition=block), pe_axis="W")


def test_the_phase_encode_axis_source_is_stamped() -> None:
    twin = DigitalTwinDegradation(
        _sim(), pe_axis="H", pe_axis_source="data.acquisition.phase_encode_axis"
    )
    record = twin.applied_record()
    assert (record["pe_axis"], record["pe_axis_source"]) == (
        "H",
        "data.acquisition.phase_encode_axis",
    )


def test_the_profile_survives_the_provenance_cap() -> None:
    from spectramr.infrastructure.training.snapshot_provenance import _scalarize

    block = {"scanner_profile": "fastmri_3T"}
    sim = DigitalTwinSimulator.from_config(
        DigitalTwinConfig(enable_b0=False, enable_b1=False, acquisition=block),
        (32, 32),
        field_strength_t=3.0,
    )
    record = DigitalTwinDegradation(sim, pe_axis="W").applied_record()
    assert _scalarize(record) == record
    assert record["scanner_profile_sha256"] == sim.scanner_profile.meta_sha256()






def test_a_sampling_pattern_the_loader_cannot_draw_is_refused() -> None:
    from spectramr.data.plane.project.tio_physics import PhysicsInformedMasking

    with pytest.raises(ValueError, match="cannot draw"):
        PhysicsInformedMasking(mask_direction="y", acceleration=8, sampling_pattern="poisson_disk")
    with pytest.raises(ValueError, match="Unknown sampling pattern"):
        PhysicsInformedMasking(mask_direction="y", acceleration=8, sampling_pattern="not_a_pattern")


# --- PhysicsInformedMasking: undersampling.sampling_pattern: sle_kappa ---








def test_a_trajectory_pattern_is_refused_by_the_line_mask() -> None:
    from spectramr.data.plane.project.tio_physics import PhysicsInformedMasking

    with pytest.raises(ValueError, match="cannot draw"):
        PhysicsInformedMasking(mask_direction="y", sampling_pattern="spiral")




def test_unset_mask_direction_raises() -> None:
    """PLANTED: an unset direction on a Cartesian line mask took the first axis silently.

    On M4Raw that is the readout (dim -2), so every such arm masked the wrong axis.
    """
    from spectramr.data.plane.project.tio_physics import PhysicsInformedMasking

    with pytest.raises(ValueError, match="mask_direction"):
        PhysicsInformedMasking(acceleration=4, center_fraction=0.08)


def test_unset_mask_direction_passes_without_a_line_mask() -> None:
    """R=1 builds no line mask, so the direction is not read and may stay unset."""
    from spectramr.data.plane.project.tio_physics import PhysicsInformedMasking

    PhysicsInformedMasking(acceleration=1)
    PhysicsInformedMasking(acceleration=1.0, center_fraction=0.08)


@pytest.mark.parametrize(
    ("acceleration", "trajectory", "twin", "expected"),
    [
        (4, "cartesian", False, True),
        (1, "cartesian", False, False),
        (4, "radial", False, False),
        (4, None, False, False),
        (4, "cartesian", True, False),
    ],
)
def test_loader_builds_line_mask_follows_the_builder(acceleration, trajectory, twin, expected) -> None:
    """The one predicate the audit and the rss_image route both read."""
    from spectramr.config.schemas.loader_mask_rules import loader_builds_line_mask

    assert loader_builds_line_mask(acceleration, trajectory, twin) is expected


# --- seeding and coil maps -------------------------------------------------------------


def _seeded_twin(**kw) -> DigitalTwinDegradation:
    return DigitalTwinDegradation(_sim(), degradation_only=True, pe_axis="W", run_seed=7, **kw)


def _subj(file_id: str = "f0", slice_index: int = 0) -> tio.Subject:
    s = _subject()
    s["file_id"], s["slice_index"] = file_id, slice_index
    return s


def test_corruption_is_a_pure_function_of_seed_subject_and_slice_across_fresh_instances() -> None:
    a = _seeded_twin()(_subj())["input"].data
    b = _seeded_twin()(_subj())["input"].data  # a fresh instance stands for another worker
    assert torch.equal(a, b)
    assert not torch.equal(a, _seeded_twin()(_subj(slice_index=1))["input"].data)
    assert not torch.equal(a, _seeded_twin()(_subj(file_id="f1"))["input"].data)






def test_a_seeded_subject_without_file_id_raises() -> None:
    with pytest.raises(ValueError, match="file_id"):
        _seeded_twin()(tio.Subject(kspace=tio.ScalarImage(tensor=torch.randn(2, 32, 32, 1))))




class _Recorder:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(self, image, **kwargs):
        self.calls.append(kwargs)
        return image, None, None


def _maps_subject(maps: torch.Tensor) -> tio.Subject:
    s = _subj()
    s["sensitivity_complex"] = tio.ScalarImage(tensor=maps)
    return s






@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("shape", [(1, 6, 5, 1), (3, 6, 5, 1), (3, 6, 5, 4)])
@pytest.mark.parametrize("strided", [False, True])
def test_channel_stack_matches_frozen_tio_physics_expression(dtype, shape, strided):
    from spectramr.data.volume_types import complex_to_channel_stacked

    g = torch.Generator().manual_seed(0)
    x = torch.randn(*shape, 2, generator=g, dtype=torch.float32 if dtype == torch.complex64 else torch.float64)
    x = torch.view_as_complex(x.contiguous())
    if strided:
        x = x.permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3)
        assert not x.is_contiguous() or x.shape[1] == 1
    old = torch.view_as_real(x).permute(0, 4, 1, 2, 3).flatten(0, 1).contiguous()
    new = complex_to_channel_stacked(x, dim=0)
    assert torch.equal(new, old)
    assert new.dtype == old.dtype and new.shape == old.shape
    assert new.data_ptr() != torch.view_as_real(x).data_ptr()


def test_twin_seeding_is_not_an_option() -> None:
    with pytest.raises(TypeError, match="seeding"):
        DigitalTwinDegradation(_twin((16, 16)), pe_axis="W", seeding="per_voxel")
