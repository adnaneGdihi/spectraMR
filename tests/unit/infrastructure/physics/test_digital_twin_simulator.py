"""Unit tests for Digital Twin Simulator.

Tests marker builders, motion models, corruption functions,
and the full DigitalTwinSimulator pipeline.
"""

from __future__ import annotations

import math
import random
import typing

import pytest
import torch

from spectramr.infrastructure.physics.digital_twin.fields import (
    gre_flip_modulation,
    simulate_b0_inhomogeneity,
    simulate_b1_bias_field,
)
from spectramr.infrastructure.physics.digital_twin.kspace_phase import (
    simulate_chemical_shift,
    simulate_eddy_current,
    simulate_gibbs_ringing,
)
from spectramr.infrastructure.physics.digital_twin.rf_interference import (
    simulate_rf_crosstalk,
    simulate_spike_noise,
    simulate_spike_noise_volume,
)
from spectramr.infrastructure.physics.digital_twin.undersampling import simulate_undersampling
from spectramr.infrastructure.physics.digital_twin.image_geometry import (
    simulate_b0_geometric_distortion,
)
from spectramr.infrastructure.physics.digital_twin.magic_angle import simulate_magic_angle
from spectramr.infrastructure.physics.digital_twin.motion import (
    simulate_elastic_motion,
    simulate_periodic_motion,
    simulate_random_shot_motion,
    simulate_rigid_motion_kspace,
)
from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator
from spectramr.infrastructure.physics.digital_twin.undersampling import (
    DEFAULT_CENTER_FRACTION,
    kept_line_count,
    max_realisable_acceleration,
    outer_line_count,
    realised_acceleration,
)
from spectramr.infrastructure.physics.fft_ops import fft2c, fftnc

# ──────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────

IM_SIZE = (64, 64)


@pytest.fixture()
def complex_image() -> torch.Tensor:
    """Complex [1, 1, H, W] image with a bright disc."""
    H, W = IM_SIZE
    # N806: upper-case here matches H, W on the line above and the image-space
    # convention used throughout the physics tree. Lower-casing only these two
    # would be less readable, not more.
    Y, X = torch.meshgrid(
        torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij"
    )
    mag = (X**2 + Y**2 < 0.5).float()
    return torch.complex(mag, torch.zeros_like(mag)).unsqueeze(0).unsqueeze(0)


@pytest.fixture()
def complex_kspace(complex_image: torch.Tensor) -> torch.Tensor:
    """K-space of the disc phantom."""
    return fft2c(complex_image)


# ──────────────────────────────────────────────────────────────────────
# B0 geometric distortion — real-field injection (VF real-reference seam)
# ──────────────────────────────────────────────────────────────────────


class TestB0ExternalField:
    """``external_b0_field`` makes the twin apply a REAL B0 map instead of a
    randomly-generated one — the seam that turns VF field-scoring from
    self-consistency into real-reference grading."""

    def test_external_field_applied_verbatim(self) -> None:
        H = W = 16
        img = torch.complex(torch.randn(1, 1, H, W), torch.randn(1, 1, H, W))
        real_b0 = torch.full((1, H, W), 123.0)  # known real field, 123 Hz
        _, b0_map, shift_y = simulate_b0_geometric_distortion(
            img, (H, W), return_field=True, external_b0_field=real_b0, sequence="epi"
        )
        assert torch.allclose(b0_map, real_b0, atol=1e-3)  # REAL field, not random
        assert shift_y.abs().mean() > 0  # EPI: a non-zero field induces a PE displacement

    def test_spin_warp_shifts_along_readout_only(self) -> None:
        """Spin-warp/TSE: the PE bandwidth is infinite, so dB0 moves the voxel along readout
        by exactly dB0 / BW_pixel and not at all along PE."""
        n, dwell = 64, 5e-5
        imp = torch.zeros(1, 1, n, n, dtype=torch.complex64)
        imp[..., 32, 32] = 1.0
        field = torch.full((1, n, n), 3.0 / (n * dwell))  # exactly 3 px
        out, _, shift_y = simulate_b0_geometric_distortion(
            imp, (n, n), dwell_time=dwell, return_field=True, external_b0_field=field
        )
        m = out.abs().squeeze()
        yy, xx = torch.meshgrid(torch.arange(n).float(), torch.arange(n).float(), indexing="ij")
        assert (m * yy).sum() / m.sum() == pytest.approx(32.0, abs=1e-4)
        assert (m * xx).sum() / m.sum() == pytest.approx(29.0, abs=1e-4)
        assert shift_y.abs().max() == 0.0

    def test_unknown_sequence_raises(self) -> None:
        img = torch.zeros(1, 1, 8, 8, dtype=torch.complex64)
        with pytest.raises(ValueError, match="sequence"):
            simulate_b0_geometric_distortion(img, (8, 8), sequence="tse")

    def test_external_field_4d_and_resize_accepted(self) -> None:
        H = W = 16
        img = torch.complex(torch.randn(1, 1, H, W), torch.randn(1, 1, H, W))
        # supply [B, 1, h, w] at a different resolution → squeezed + resized
        real_b0 = torch.full((1, 1, 8, 8), 50.0)
        _, b0_map, _ = simulate_b0_geometric_distortion(
            img, (H, W), return_field=True, external_b0_field=real_b0
        )
        assert tuple(b0_map.shape) == (1, H, W)
        assert torch.allclose(b0_map, torch.full((1, H, W), 50.0), atol=1.0)

    def test_without_external_field_is_random_default(self) -> None:
        # regression: omitting external_b0_field keeps the existing random model
        H = W = 16
        img = torch.complex(torch.randn(1, 1, H, W), torch.randn(1, 1, H, W))
        _, b0_map, _ = simulate_b0_geometric_distortion(img, (H, W), return_field=True)
        assert b0_map.std() > 0  # spatially-varying random field

    def test_forward_threads_external_field_to_last_b0(self) -> None:
        """The simulator's forward threads external_b0_field → last_b0_field, so
        scoring grades against the real field, not a random one."""
        sim = DigitalTwinSimulator(
            im_size=IM_SIZE,
            enable_motion=False,
            enable_b0_distortion=True,
            snr_range=(100.0, 100.0),
        )
        img = torch.complex(torch.randn(1, 1, *IM_SIZE), torch.randn(1, 1, *IM_SIZE))
        real_b0 = torch.full((1, *IM_SIZE), 77.0)
        sim(img, external_b0_field=real_b0)
        assert sim.last_b0_field is not None
        assert abs(float(sim.last_b0_field.mean()) - 77.0) < 1.0  # the REAL field

    def test_phase_path_external_field_sets_last_b0(self) -> None:
        """The PHASE B0 path (enable_b0, no geometric distortion) also exposes the
        real B0 as last_b0_field — so the phase-domain arms can be graded."""
        sim = DigitalTwinSimulator(
            im_size=IM_SIZE,
            enable_motion=False,
            enable_b0=True,
            enable_b0_distortion=False,
            snr_range=(100.0, 100.0),
        )
        img = torch.complex(torch.randn(1, 1, *IM_SIZE), torch.randn(1, 1, *IM_SIZE))
        real_b0 = torch.full((1, *IM_SIZE), 60.0)
        sim(img, external_b0_field=real_b0)
        assert sim.last_b0_field is not None
        assert abs(float(sim.last_b0_field.mean()) - 60.0) < 1.0

    def test_simulate_b0_inhomogeneity_accepts_external_field(self) -> None:
        from spectramr.infrastructure.physics.fft_ops import fft2c

        img = torch.complex(torch.randn(1, 1, 16, 16), torch.randn(1, 1, 16, 16))
        out = simulate_b0_inhomogeneity(
            fft2c(img), (16, 16), external_b0_field=torch.full((1, 1, 16, 16), 50.0)
        )
        assert out.shape == img.shape  # runs end-to-end with a real field


# ──────────────────────────────────────────────────────────────────────
# Motion Model Tests
# ──────────────────────────────────────────────────────────────────────


class TestMotionModels:
    """Tests for motion simulation functions."""

    def test_rigid_shape(self, complex_kspace: torch.Tensor) -> None:
        """Rigid motion preserves shape."""
        out = simulate_rigid_motion_kspace(complex_kspace)
        assert out.shape == complex_kspace.shape

    def test_rigid_translation_only_preserves_energy(self, complex_kspace: torch.Tensor) -> None:
        """Pure-translation rigid motion (max_rotation=0) preserves energy.

        With rotation disabled the operator reduces to per-PE-line
        Fourier shift ramps, which preserve energy by Parseval. When
        ``max_rotation > 0`` the operator includes an image-space
        rotation step (grid_sample with bilinear interpolation) which
        loses ~1-2% energy; that is physically correct and is
        verified by the C1-regression test in test_digital_twin_fixes.
        """
        out = simulate_rigid_motion_kspace(complex_kspace, max_translation=3.0, max_rotation=0.0)
        energy_in = (complex_kspace.abs() ** 2).sum()
        energy_out = (out.abs() ** 2).sum()
        assert torch.allclose(energy_in, energy_out, rtol=1e-4)

    def test_periodic_shape(self, complex_kspace: torch.Tensor) -> None:
        """Periodic motion preserves shape."""
        out = simulate_periodic_motion(complex_kspace, amplitude=2.0, frequency=3.0)
        assert out.shape == complex_kspace.shape

    def test_periodic_energy_preserved(self, complex_kspace: torch.Tensor) -> None:
        """Periodic motion (phase-only per line) preserves energy."""
        out = simulate_periodic_motion(complex_kspace)
        energy_in = (complex_kspace.abs() ** 2).sum()
        energy_out = (out.abs() ** 2).sum()
        assert torch.allclose(energy_in, energy_out, rtol=1e-4)

    def test_random_shot_shape(self, complex_kspace: torch.Tensor) -> None:
        """Random shot motion preserves shape."""
        out = simulate_random_shot_motion(complex_kspace, max_shift=1.5)
        assert out.shape == complex_kspace.shape

    def test_random_shot_energy_preserved(self, complex_kspace: torch.Tensor) -> None:
        """Random shot motion (phase-only per line) preserves energy."""
        out = simulate_random_shot_motion(complex_kspace)
        energy_in = (complex_kspace.abs() ** 2).sum()
        energy_out = (out.abs() ** 2).sum()
        assert torch.allclose(energy_in, energy_out, rtol=1e-4)

    def test_elastic_shape(self, complex_kspace: torch.Tensor) -> None:
        """Elastic motion preserves shape."""
        out = simulate_elastic_motion(complex_kspace, im_size=IM_SIZE, num_modes=3, amplitude=1.0)
        assert out.shape == complex_kspace.shape


# ──────────────────────────────────────────────────────────────────────
# Corruption Function Tests
# ──────────────────────────────────────────────────────────────────────


class TestCorruptionFunctions:
    """Tests for scanner artifact simulation functions."""

    def test_b0_shape(self, complex_kspace: torch.Tensor) -> None:
        out = simulate_b0_inhomogeneity(complex_kspace, IM_SIZE, strength=0.3)
        assert out.shape == complex_kspace.shape

    def test_b1_shape(self, complex_image: torch.Tensor) -> None:
        out = simulate_b1_bias_field(complex_image, IM_SIZE, strength=0.2)
        assert out.shape == complex_image.shape

    def test_gre_flip_modulation_is_the_small_tr_ernst_ratio(self) -> None:
        kappa = torch.tensor([0.6, 1.0, 1.4])
        out = gre_flip_modulation(kappa, math.radians(30.0))
        expected = torch.sin(kappa * math.radians(30.0)) / math.sin(math.radians(30.0))
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        assert float(out[1]) == pytest.approx(1.0)

    def test_undersampling_reduces_energy(self, complex_kspace: torch.Tensor) -> None:
        """Undersampling zeros out k-space lines → less total energy."""
        out = simulate_undersampling(complex_kspace, acceleration=4.0)
        assert (out.abs() ** 2).sum() < (complex_kspace.abs() ** 2).sum()

    def test_gibbs_reduces_energy(self, complex_kspace: torch.Tensor) -> None:
        """Gibbs truncation removes outer k-space → less energy."""
        out = simulate_gibbs_ringing(complex_kspace, truncation_fraction=0.7)
        assert (out.abs() ** 2).sum() <= (complex_kspace.abs() ** 2).sum()

    def test_chemical_shift_shape(self, complex_kspace: torch.Tensor) -> None:
        out = simulate_chemical_shift(complex_kspace, IM_SIZE, shift_pixels=3.0)
        assert out.shape == complex_kspace.shape

    def test_chemical_shift_at_zero_shift_is_the_identity(
        self, complex_kspace: torch.Tensor
    ) -> None:
        """No shift means no chemical shift. This is the clean anchor of the D16 axis.

        It was not. The shifted fat was added on top of the FULL water signal, so the
        operator applied a ``(1 + fat_fraction)`` global gain even at ``shift_pixels=0``
        -- the "clean" end of the severity axis came back 1.35x brighter than its input.
        rel-L2 vs the reference then *decreased* as severity rose, and every L2-family
        metric (PSNR/NMSE/MSE) scored the axis backwards.
        """
        out = simulate_chemical_shift(complex_kspace, IM_SIZE, shift_pixels=0.0)
        assert torch.allclose(out, complex_kspace, atol=1e-5)

    def test_chemical_shift_partitions_signal_rather_than_amplifying_it(
        self, complex_kspace: torch.Tensor
    ) -> None:
        """Fat is DISPLACED, not conjured: the operator must not add energy.

        A fraction ``fat_fraction`` of the signal resonates at the fat frequency and is
        displaced along readout; the remaining water fraction is not. Total energy is
        redistributed, so it cannot exceed the input's (the two components partially
        cancel where they overlap).
        """
        out = simulate_chemical_shift(complex_kspace, IM_SIZE, shift_pixels=3.0)
        energy_in = (complex_kspace.abs() ** 2).sum()
        energy_out = (out.abs() ** 2).sum()
        assert energy_out <= energy_in * (1.0 + 1e-4), (
            "chemical shift amplified the signal; it must partition it "
            f"({energy_out:.4f} > {energy_in:.4f})"
        )
        # ...and it must actually DO something at a non-zero shift.
        assert not torch.allclose(out, complex_kspace, atol=1e-5)

    def test_eddy_current_shape(self, complex_kspace: torch.Tensor) -> None:
        out = simulate_eddy_current(complex_kspace, strength=0.1)
        assert out.shape == complex_kspace.shape

    def test_eddy_energy_preserved(self, complex_kspace: torch.Tensor) -> None:
        """Eddy current (phase-only per line) preserves energy."""
        out = simulate_eddy_current(complex_kspace, strength=0.1)
        energy_in = (complex_kspace.abs() ** 2).sum()
        energy_out = (out.abs() ** 2).sum()
        assert torch.allclose(energy_in, energy_out, rtol=1e-4)

    def test_spike_noise_shape(self, complex_kspace: torch.Tensor) -> None:
        out = simulate_spike_noise(complex_kspace, probability=0.01)
        assert out.shape == complex_kspace.shape

    def test_spike_noise_adds_energy(self, complex_kspace: torch.Tensor) -> None:
        """Spike noise adds random points → more total energy (statistically)."""
        torch.manual_seed(42)
        out = simulate_spike_noise(complex_kspace, probability=0.05, spike_amplitude=10.0)
        assert (out.abs() ** 2).sum() > (complex_kspace.abs() ** 2).sum()

    def test_spike_noise_volume_fraction_amplitude_shared_positions(self) -> None:
        p = 0.05
        g = torch.Generator().manual_seed(3)
        shape = (1, 3, 16, 32, 32)
        x = torch.complex(torch.randn(shape, generator=g), torch.randn(shape, generator=g))
        k = fftnc(x, (-3, -2, -1))
        torch.manual_seed(0)
        spikes = simulate_spike_noise_volume(k, probability=p) - k
        hit = spikes.abs() > 0
        assert torch.equal(hit, hit[:, :1].expand_as(hit))  # one (kz, ky, kx) for every coil
        assert abs(float(hit[:, 0].float().mean()) - p) < 0.05 * p
        rms = float(k.abs().pow(2).mean().sqrt())
        spike_rms = float(spikes[hit].abs().pow(2).mean().sqrt())
        assert abs(spike_rms - 5 * rms) < 0.05 * 5 * rms

    def test_spike_noise_volume_one_plane_matches_2d(self, complex_kspace: torch.Tensor) -> None:
        k = complex_kspace.expand(2, 2, -1, -1).contiguous()
        torch.manual_seed(4)
        a = simulate_spike_noise(k, probability=0.03)
        torch.manual_seed(4)
        b = simulate_spike_noise_volume(k.unsqueeze(2), probability=0.03).squeeze(2)
        assert torch.equal(a, b)

    def test_rf_crosstalk_shape(self, complex_image: torch.Tensor) -> None:
        out = simulate_rf_crosstalk(complex_image, crosstalk_fraction=0.05)
        assert out.shape == complex_image.shape


# ──────────────────────────────────────────────────────────────────────
# Full Pipeline Tests
# ──────────────────────────────────────────────────────────────────────


class TestDigitalTwinSimulator:
    """Tests for the full Digital Twin pipeline."""

    @pytest.mark.parametrize("marker_type", ["gaussian", "cross"])
    @pytest.mark.parametrize("motion_type", ["rigid", "periodic", "random_shot", "elastic"])
    def test_full_pipeline_shape(
        self,
        complex_image: torch.Tensor,
        marker_type: str,
        motion_type: str,
    ) -> None:
        """Pipeline output shape matches input for all combinations."""
        sim = DigitalTwinSimulator(
            im_size=IM_SIZE,
            marker_type=marker_type,
            motion_type=motion_type,
            enable_chemical_shift=True,
            enable_eddy_current=True,
            enable_spike_noise=True,
            enable_rf_crosstalk=True,
        )
        corrupted, prior, joint_clean = sim(complex_image)
        assert corrupted.shape == complex_image.shape
        assert joint_clean.shape == complex_image.shape

    def test_invalid_motion_type(self) -> None:
        """Invalid motion_type raises ValueError."""
        with pytest.raises(ValueError, match="Unknown motion_type"):
            DigitalTwinSimulator(im_size=IM_SIZE, motion_type="invalid")

    def test_all_corruptions_disabled(self, complex_image: torch.Tensor) -> None:
        """With all corruptions disabled, output should still embed markers."""
        sim = DigitalTwinSimulator(
            im_size=IM_SIZE,
            enable_motion=False,
            enable_b0=False,
            enable_b1=False,
            enable_undersampling=False,
            enable_gibbs=False,
            enable_chemical_shift=False,
            enable_eddy_current=False,
            enable_spike_noise=False,
            enable_rf_crosstalk=False,
            snr_range=(100.0, 100.0),  # Very low noise
        )
        corrupted, prior, joint_clean = sim(complex_image)
        # Joint clean should have markers → differ from anatomy
        diff = (joint_clean.abs() - complex_image.abs()).sum()
        assert diff > 0, "Markers should be embedded"

    def test_marker_mask_shape(self) -> None:
        """marker_mask property returns correct shape."""
        sim = DigitalTwinSimulator(im_size=IM_SIZE)
        assert sim.marker_mask.shape == (1, 1, *IM_SIZE)


# ---------------------------------------------------------------------------
# Composite motion + amplitude curriculum (2026-05-26)
# ---------------------------------------------------------------------------
#
# Composite: multiple motion models applied sequentially in k-space to build
# mixed patterns. Curriculum: a severity multiplier annealed start→end over
# ramp_iters so training can start with high motion (off the identity
# solution) and relax to the nominal regime. Both are opt-in; the defaults
# preserve the single-motion_type, constant-amplitude behaviour.


def _img(h: int = 64) -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(1, 1, h, h, dtype=torch.complex64)


def test_composite_motion_runs_and_differs_from_single() -> None:
    img = _img()
    single = DigitalTwinSimulator(
        im_size=(64, 64), motion_type="rigid", enable_motion=True, enable_b0=False, enable_b1=False
    )
    comp = DigitalTwinSimulator(
        im_size=(64, 64),
        motion_composite=["rigid", "periodic", "random_shot"],
        enable_motion=True,
        enable_b0=False,
        enable_b1=False,
    )
    torch.manual_seed(1)
    out_single = single(img.clone())[0]
    torch.manual_seed(1)
    out_comp = comp(img.clone())[0]
    assert out_comp.shape == out_single.shape
    # Stacking three motion models must change the corruption.
    assert not torch.allclose(out_single, out_comp, atol=1e-4)


def test_composite_motion_rejects_unknown_entry() -> None:
    with pytest.raises(ValueError, match="motion_composite"):
        DigitalTwinSimulator(im_size=(64, 64), motion_composite=["rigid", "banana"])


def test_empty_composite_falls_back_to_single_motion_type() -> None:
    """Default (no composite) must be identical to the legacy single path."""
    img = _img()
    a = DigitalTwinSimulator(
        im_size=(64, 64),
        motion_type="periodic",
        enable_motion=True,
        enable_b0=False,
        enable_b1=False,
    )
    b = DigitalTwinSimulator(
        im_size=(64, 64),
        motion_type="periodic",
        motion_composite=[],
        enable_motion=True,
        enable_b0=False,
        enable_b1=False,
    )
    # The host ``random`` picks the seed-plan call index, so both RNGs are reset per call.
    torch.manual_seed(2)
    random.seed(2)
    out_a = a(img.clone())[0]
    torch.manual_seed(2)
    random.seed(2)
    out_b = b(img.clone())[0]
    assert torch.allclose(out_a, out_b, atol=1e-6)


def test_motion_severity_is_a_constant_floor() -> None:
    """Severity is a sustained constant, not an annealing schedule.

    Annealing high→mild would let the near-clean input leak the target at the
    end of training, so the simulator exposes only a constant multiplier and
    has no step-driven curriculum that could lower it over training.
    """
    sim = DigitalTwinSimulator(im_size=(64, 64), motion_severity=2.5)
    assert sim._motion_severity == pytest.approx(2.5)
    assert not hasattr(sim, "set_iteration")


def test_default_motion_severity_is_nominal() -> None:
    sim = DigitalTwinSimulator(im_size=(64, 64))
    assert sim._motion_severity == pytest.approx(1.0)


def test_set_motion_severity_scales_translation() -> None:
    """Higher severity ⇒ larger motion ⇒ larger deviation from clean."""
    img = _img()
    sim = DigitalTwinSimulator(
        im_size=(64, 64),
        motion_type="rigid",
        enable_motion=True,
        enable_b0=False,
        enable_b1=False,
    )
    clean_k = fft2c(img)
    sim.set_motion_severity(0.0)
    torch.manual_seed(3)
    low = (sim._apply_motion(clean_k) - clean_k).abs().mean()
    sim.set_motion_severity(4.0)
    torch.manual_seed(3)
    high = (sim._apply_motion(clean_k) - clean_k).abs().mean()
    assert high > low


# ---------------------------------------------------------------------------
# degradation_only + from_config (transversal data-transform support)
# ---------------------------------------------------------------------------


def test_degradation_only_skips_marker_embedding() -> None:
    """marker_prior must be an all-zero placeholder when markers are skipped."""
    img = _img()
    sim = DigitalTwinSimulator(
        im_size=(64, 64),
        motion_type="rigid",
        enable_motion=True,
        enable_b0=False,
        enable_b1=False,
    )
    _corrupted, marker_prior, _clean = sim(img.clone(), degradation_only=True)
    assert torch.count_nonzero(marker_prior) == 0


def test_degradation_only_differs_from_marker_path() -> None:
    img = _img()
    sim = DigitalTwinSimulator(
        im_size=(64, 64),
        motion_type="rigid",
        enable_motion=True,
        enable_b0=False,
        enable_b1=False,
    )
    torch.manual_seed(7)
    with_markers = sim(img.clone(), degradation_only=False)[0]
    torch.manual_seed(7)
    without = sim(img.clone(), degradation_only=True)[0]
    # The marker path stamps fiducials into the corner; degradation-only does not.
    assert not torch.allclose(with_markers, without, atol=1e-4)


def test_from_config_maps_motion_fields() -> None:
    from spectramr.config.schemas.physics import DigitalTwinConfig

    cfg = DigitalTwinConfig(motion_composite=["rigid", "periodic"], motion_severity=2.5)
    sim = DigitalTwinSimulator.from_config(cfg, (64, 64))
    assert sim.im_size == (64, 64)
    assert sim.motion_composite == ["rigid", "periodic"]
    assert sim._motion_severity == pytest.approx(2.5)


def test_motion_severity_saturates_not_amplifies_gradient() -> None:
    """Severity must not overwhelm the gradient.

    Motion is energy-preserving, so raising severity makes the task harder but
    the corrupted input's distance from the target is bounded by the signal
    energy — loss and gradient SATURATE rather than growing. Guards against a
    future change that makes severity scale signal *amplitude* (which would
    let the gradient blow up).
    """

    clean = _img() / _img().abs().max()
    distances = []
    for sev in [1.0, 4.0, 16.0, 32.0]:
        sim = DigitalTwinSimulator(
            im_size=(64, 64),
            motion_type="rigid",
            motion_severity=sev,
            enable_b0=False,
            enable_b1=False,
        )
        torch.manual_seed(1)
        random.seed(1)
        corrupted, _, _ = sim(clean.clone(), degradation_only=True)
        distances.append((corrupted - clean).abs().norm().item())

    # Distance is bounded (no growth with severity): the max over high
    # severities must not exceed the severity=1 value by more than a small
    # margin — i.e. it has saturated, not amplified.
    base = distances[0]
    assert max(distances) <= base * 1.15, (
        f"corruption distance grew with severity (should saturate): {distances}"
    )


# ---------------------------------------------------------------------------
# Diffusion timestep coupling: corruption_factor must drive EVERY degradation
# (2026-05-26). Bug: motion ignored corruption_factor, so the cold-diffusion
# forward operator was discontinuous at t=0 (D(x,0) != x). b1 ignored its
# degradation_range. from_config dropped progressive_degradations/ranges.
# ---------------------------------------------------------------------------


def test_motion_honors_corruption_factor_continuity() -> None:
    """At corruption_factor=0 the operator must be (near) identity.

    Motion is the only enabled degradation; at cf=0 the corrupted image must
    collapse back to the clean anatomy. Pre-fix motion ignored cf and stayed
    at full severity, breaking the cold-diffusion D(x,0)=x assumption.
    """
    clean = _img() / _img().abs().max()
    sim = DigitalTwinSimulator(
        im_size=(64, 64),
        motion_type="rigid",
        motion_severity=4.0,
        enable_b0=False,
        enable_b1=False,
    )
    torch.manual_seed(5)
    corrupted0, _, _ = sim(clean.clone(), corruption_factor=0.0, degradation_only=True)
    assert torch.allclose(corrupted0, clean, atol=1e-2), (
        "D(x, t=0) must be ~identity but motion was applied at full severity"
    )
    torch.manual_seed(5)
    corrupted1, _, _ = sim(clean.clone(), corruption_factor=1.0, degradation_only=True)
    # At cf=1 motion is fully applied → far from clean.
    assert (corrupted1 - clean).abs().mean() > (corrupted0 - clean).abs().mean() * 5


def test_motion_corruption_ramps_with_cf() -> None:
    """Motion deviation must increase monotonically with corruption_factor."""
    clean = _img() / _img().abs().max()
    sim = DigitalTwinSimulator(
        im_size=(64, 64),
        motion_type="rigid",
        # At 3 px the per-line jitter already decorrelates k-space at cf=0.25 and the mean
        # deviation is flat (~0.34) to cf=1, so the ordering there is set by the draw.
        motion_severity=0.5,
        enable_b0=False,
        enable_b1=False,
    )
    devs = []
    for cf in (0.0, 0.25, 0.5, 1.0):
        torch.manual_seed(9)  # identical random draw; only cf scales it
        corrupted, _, _ = sim(clean.clone(), corruption_factor=cf, degradation_only=True)
        devs.append((corrupted - clean).abs().mean().item())
    assert devs[0] < devs[1] < devs[2] < devs[3], f"not monotone in cf: {devs}"


def test_b1_strength_respects_degradation_range() -> None:
    """b1 must honor its degradation_range, not the raw corruption_factor."""
    clean = _img() / _img().abs().max()
    common = dict(
        im_size=(64, 64),
        enable_motion=False,
        enable_b0=False,
        enable_b1=True,
        progressive_degradations=["b1"],
    )
    sim_off = DigitalTwinSimulator(degradation_ranges={"b1": (0.0, 0.0)}, **common)
    sim_on = DigitalTwinSimulator(degradation_ranges={"b1": (1.0, 1.0)}, **common)
    torch.manual_seed(11)
    out_off, _, _ = sim_off(clean.clone(), corruption_factor=1.0, degradation_only=True)
    torch.manual_seed(11)
    out_on, _, _ = sim_on(clean.clone(), corruption_factor=1.0, degradation_only=True)
    # range (0,0) ⇒ no B1; range (1,1) ⇒ full B1. Pre-fix both used raw cf=1
    # and were identical.
    assert not torch.allclose(out_off, out_on, atol=1e-3)


def test_from_config_forwards_progressive_degradations_and_ranges() -> None:
    from spectramr.config.schemas.physics import DigitalTwinConfig

    cfg = DigitalTwinConfig(
        progressive_degradations=["motion", "b0"],
        degradation_ranges={"motion": (0.1, 0.9), "b0": (0.0, 0.5)},
    )
    sim = DigitalTwinSimulator.from_config(cfg, (64, 64))
    assert sim.progressive_degradations == ["motion", "b0"]
    assert sim.degradation_ranges == {"motion": (0.1, 0.9), "b0": (0.0, 0.5)}


def test_degrade_at_maps_timestep_to_corruption() -> None:
    """degrade_at(t) is the timestep-indexed forward operator for diffusion."""
    clean = _img() / _img().abs().max()
    sim = DigitalTwinSimulator(
        im_size=(64, 64),
        motion_type="rigid",
        motion_severity=4.0,
        enable_b0=False,
        enable_b1=False,
    )
    torch.manual_seed(5)
    x0 = sim.degrade_at(clean.clone(), t=0, num_timesteps=10)
    torch.manual_seed(5)
    xT = sim.degrade_at(clean.clone(), t=10, num_timesteps=10)
    assert x0.shape == clean.shape
    assert torch.allclose(x0, clean, atol=1e-2)  # t=0 ⇒ identity
    assert (xT - clean).abs().mean() > (x0 - clean).abs().mean() * 5


# ──────────────────────────────────────────────────────────────────────
# Undersampling mask exposure (2026-06-02: feed DC layers the measurement)
# ──────────────────────────────────────────────────────────────────────


def test_simulate_undersampling_return_mask_roundtrip() -> None:
    """``return_mask=True`` yields the binary mask that produced the output."""
    torch.manual_seed(0)
    k = torch.randn(2, 1, 64, 64, dtype=torch.complex64)
    masked, mask = simulate_undersampling(k, acceleration=8.0, return_mask=True)
    assert mask.shape == (1, 1, 64, 64) or mask.shape == (1, 1, 64, 1)
    assert torch.equal(mask, (mask > 0).float())  # binary
    assert torch.allclose(masked, k * mask)  # the mask is the one applied
    # backward-compat: default call still returns a bare tensor
    assert isinstance(simulate_undersampling(k, acceleration=8.0), torch.Tensor)


def test_simulator_exposes_last_undersampling_mask() -> None:
    """A forward pass with undersampling on populates ``last_undersampling_mask``."""
    sim = DigitalTwinSimulator(
        im_size=(64, 64),
        enable_motion=False,
        enable_b0=False,
        enable_b1=False,
        enable_undersampling=True,
        mask_axis="phase",
        phase_encode_axis=-2,
        acceleration=8.0,
    )
    assert sim.last_undersampling_mask is None  # nothing captured yet
    torch.manual_seed(1)
    clean = torch.randn(1, 1, 64, 64, dtype=torch.complex64)
    sim(clean)
    mask = sim.last_undersampling_mask
    assert mask is not None
    assert torch.equal(mask, (mask > 0).float())  # binary
    frac = mask.float().mean().item()
    assert 0.0 < frac < 1.0  # some lines sampled, some not


def test_simulator_mask_none_when_undersampling_disabled() -> None:
    """No undersampling ⇒ the mask stays None (never leak a stale mask)."""
    sim = DigitalTwinSimulator(
        im_size=(64, 64),
        enable_motion=False,
        enable_b0=False,
        enable_b1=False,
        enable_undersampling=False,
    )
    torch.manual_seed(2)
    clean = torch.randn(1, 1, 64, 64, dtype=torch.complex64)
    sim(clean)
    assert sim.last_undersampling_mask is None


def test_simulate_undersampling_line_dim_minus_one_drops_columns() -> None:
    """``line_dim=-1`` keeps or drops whole columns; the kept count realises R over all lines."""
    torch.manual_seed(3)
    k = torch.randn(1, 1, 64, 64, dtype=torch.complex64)
    _, mask = simulate_undersampling(k, acceleration=4.0, return_mask=True, line_dim=-1)
    assert mask.shape == (1, 1, 1, 64)
    assert 64 / int(mask.sum().item()) == pytest.approx(4.0, rel=0.1)


def test_simulate_undersampling_rejects_a_non_plane_line_dim() -> None:
    k = torch.randn(1, 1, 64, 64, dtype=torch.complex64)
    with pytest.raises(ValueError, match="line_dim"):
        simulate_undersampling(k, line_dim=0)


def test_twin_mask_axis_phase_on_columns_when_phase_encode_is_minus_one() -> None:
    sim = DigitalTwinSimulator(
        im_size=(64, 64),
        enable_motion=False,
        enable_b0=False,
        enable_b1=False,
        enable_undersampling=True,
        acceleration=4.0,
        mask_axis="phase",
        phase_encode_axis=-1,
    )
    assert sim.undersampling_line_axis == "x"
    torch.manual_seed(4)
    sim(torch.randn(1, 1, 64, 64, dtype=torch.complex64))
    assert sim.last_undersampling_mask.shape == (1, 1, 1, 64)


def test_twin_mask_axis_phase_on_rows_when_phase_encode_is_minus_two() -> None:
    sim = DigitalTwinSimulator(
        im_size=(64, 64),
        enable_motion=False,
        enable_b0=False,
        enable_b1=False,
        enable_undersampling=True,
        acceleration=4.0,
        mask_axis="phase",
        phase_encode_axis=-2,
    )
    assert sim.undersampling_line_axis == "y"
    torch.manual_seed(5)
    sim(torch.randn(1, 1, 64, 64, dtype=torch.complex64))
    assert sim.last_undersampling_mask.shape == (1, 1, 64, 1)


def test_twin_mask_axis_unset_is_refused_when_the_twin_undersamples() -> None:
    """Planted violation: the unset axis used to mask rows, the M4Raw readout."""
    with pytest.raises(ValueError, match="mask_axis is unset"):
        DigitalTwinSimulator(im_size=(64, 64), enable_undersampling=True, acceleration=4.0)


def test_twin_mask_axis_unset_is_allowed_when_the_twin_never_masks() -> None:
    sim = DigitalTwinSimulator(im_size=(64, 64), enable_undersampling=False)
    assert sim.undersampling_line_axis is None
    with pytest.raises(ValueError, match="mask_axis is unset"), sim.at_acceleration(8.0):
        pass


def test_from_config_mask_axis_phase_resolves_to_the_phase_encode_dim() -> None:
    from spectramr.config.schemas.physics import DigitalTwinConfig

    cfg = DigitalTwinConfig(enable_undersampling=True, acceleration=4.0, mask_axis="phase")
    for pe_axis, line_axis in ((-1, "x"), (-2, "y")):
        sim = DigitalTwinSimulator.from_config(cfg, (64, 64), phase_encode_axis=pe_axis)
        assert sim.undersampling_line_axis == line_axis
        assert sim.undersampling_line_dim == pe_axis


def test_twin_mask_axis_raises_when_phase_encode_axis_is_undeclared() -> None:
    with pytest.raises(ValueError, match="phase-encode axis"):
        DigitalTwinSimulator(im_size=(64, 64), enable_undersampling=True, mask_axis="phase")


def test_from_config_forwards_mask_axis_and_phase_encode_axis() -> None:
    from spectramr.config.schemas.physics import DigitalTwinConfig

    cfg = DigitalTwinConfig(enable_undersampling=True, mask_axis="phase")
    sim = DigitalTwinSimulator.from_config(cfg, (64, 64), phase_encode_axis=-1)
    assert sim.undersampling_line_axis == "x"


# ══════════════════════════════════════════════════════════════════════
# Simulator correctness (issues #244, #246)
# ══════════════════════════════════════════════════════════════════════


class TestGibbsCleanAnchor:
    """#246 — ``truncation_fraction=1.0`` must be an exact identity.

    The window compared ``sqrt(kx^2 + ky^2)`` on a ``[-1, 1]^2`` grid — whose
    maximum is ``sqrt(2) ~ 1.414``, not 1.0 — against the retained fraction. So at
    the nominal "no Gibbs" setting the circular window still zeroed the k-space
    **corners**: 1 - pi/4 = 22.8% of the samples. The axis's declared clean anchor
    came back with a rel-L2 of 0.055 against its own input, a pedestal larger than
    the entire theta=1 distortion of several other axes.
    """

    def test_truncation_one_is_exact_identity(self) -> None:
        torch.manual_seed(0)
        k = torch.randn(1, 1, 32, 32, dtype=torch.complex64)
        assert torch.equal(simulate_gibbs_ringing(k, truncation_fraction=1.0), k)

    def test_corners_of_kspace_survive_at_truncation_one(self) -> None:
        # The corner is the sample at max radius — the one the un-normalised
        # window discarded. Its survival IS the bug's absence.
        k = torch.ones(1, 1, 16, 16, dtype=torch.complex64)
        out = simulate_gibbs_ringing(k, truncation_fraction=1.0)
        for i, j in [(0, 0), (0, 15), (15, 0), (15, 15)]:
            assert out[0, 0, i, j].abs() > 0, f"corner ({i}, {j}) was zeroed"

    def test_truncation_still_bites_below_one(self) -> None:
        k = torch.ones(1, 1, 32, 32, dtype=torch.complex64)
        kept = (simulate_gibbs_ringing(k, truncation_fraction=0.3).abs() > 0).float().mean()
        assert 0.0 < float(kept) < 0.5


class TestProgressiveDegradationRanges:
    """#244 — ``progressive_degradations`` / ``degradation_ranges`` were a no-op.

    ``_get_effective_cf`` returned ``base_cf`` for an unlisted feature, and a
    listed feature with the range ``(0.0, 1.0)`` returned ``0 + 1 * base_cf`` —
    the same thing. Since EVERY axis config declares exactly that range, the two
    branches were byte-identical and the whole mechanism was decorative, while the
    module docstring claimed it "ensures severity scales linearly with
    corruption_factor" (pitfall #15: an advertised knob nothing reads).

    Both knobs now have distinct, observable effects.
    """

    @staticmethod
    def _sim(**kw) -> DigitalTwinSimulator:
        base = dict(
            im_size=(32, 32),
            marker_type="none",
            enable_motion=False,
            enable_b0=False,
            enable_b1=False,
            snr_range=(100.0, 100.0),
        )
        base.update(kw)
        return DigitalTwinSimulator(**base)

    def test_empty_list_means_every_feature_is_progressive(self) -> None:
        """Backwards compatibility: the default every existing config relies on."""
        sim = self._sim(progressive_degradations=[], degradation_ranges={})
        assert sim._get_effective_cf("b1", 0.0) == pytest.approx(0.0)
        assert sim._get_effective_cf("b1", 0.5) == pytest.approx(0.5)
        assert sim._get_effective_cf("b1", 1.0) == pytest.approx(1.0)

    def test_unlisted_feature_is_static_when_a_list_is_declared(self) -> None:
        """The branch that used to be a no-op: unlisted != progressive."""
        sim = self._sim(progressive_degradations=["noise"])
        # Listed -> ramps with cf.
        assert sim._get_effective_cf("noise", 0.25) == pytest.approx(0.25)
        # Unlisted -> held at its configured strength, NOT ramped.
        assert sim._get_effective_cf("b1", 0.25) == pytest.approx(1.0)
        assert sim._get_effective_cf("b1", 0.0) == pytest.approx(1.0)

    def test_range_floors_the_severity(self) -> None:
        """vmin > 0 is a real floor: the degradation never fully vanishes."""
        sim = self._sim(
            progressive_degradations=["noise"],
            degradation_ranges={"noise": (0.3, 0.8)},
        )
        assert sim._get_effective_cf("noise", 0.0) == pytest.approx(0.3)
        assert sim._get_effective_cf("noise", 1.0) == pytest.approx(0.8)
        assert sim._get_effective_cf("noise", 0.5) == pytest.approx(0.55)

    def test_range_is_observable_end_to_end(self) -> None:
        """Not just arithmetic — a floored range must change the OUTPUT at cf=0."""
        clean = torch.randn(1, 1, 32, 32, dtype=torch.complex64)
        no_floor = self._sim(
            enable_b1=True,
            b1_strength=0.8,
            progressive_degradations=["b1"],
            degradation_ranges={"b1": (0.0, 1.0)},
        )
        floored = self._sim(
            enable_b1=True,
            b1_strength=0.8,
            progressive_degradations=["b1"],
            degradation_ranges={"b1": (0.9, 1.0)},
        )
        a, _, _ = no_floor(clean, corruption_factor=0.0, seed=0)
        b, _, _ = floored(clean, corruption_factor=0.0, seed=0)
        # cf=0 with no floor is (nearly) clean; with a 0.9 floor it is not.
        assert float((a - clean).norm() / clean.norm()) < 1e-4
        assert float((b - clean).norm() / clean.norm()) > 1e-2

    @pytest.mark.parametrize("bad", [(-0.1, 1.0), (0.0, 1.5), (0.8, 0.2)])
    def test_invalid_range_raises(self, bad: tuple[float, float]) -> None:
        """A knob that is read must also be validated (pitfall #15)."""
        with pytest.raises(ValueError, match="0 <= vmin <= vmax <= 1"):
            self._sim(degradation_ranges={"noise": bad})


class TestForwardSeed:
    """The ``seed`` kwarg the sweep needs to make a run reproducible.

    Every stochastic stage of the twin (motion poses, B0/B1 field draws, the
    undersampling mask, spike/zipper phases, the magic-angle fibre patches, the
    AWGN) reads the GLOBAL torch RNG, so without a seed the same
    ``(image, corruption_factor)`` gives a different answer on every call.
    """

    @staticmethod
    def _sim() -> DigitalTwinSimulator:
        return DigitalTwinSimulator(
            im_size=(32, 32),
            marker_type="none",
            motion_type="rigid",
            enable_motion=True,
            enable_b0=True,
            enable_b1=True,
            enable_undersampling=True,
            mask_axis="phase",
            phase_encode_axis=-2,
            acceleration=4.0,
            enable_spike_noise=True,
            snr_range=(10.0, 10.0),
        )

    def test_same_seed_same_output(self) -> None:
        sim = self._sim()
        clean = torch.randn(1, 1, 32, 32, dtype=torch.complex64)
        a, _, _ = sim(clean, corruption_factor=0.7, seed=3)
        b, _, _ = sim(clean, corruption_factor=0.7, seed=3)
        assert torch.equal(a, b)

    def test_different_seed_different_output(self) -> None:
        sim = self._sim()
        clean = torch.randn(1, 1, 32, 32, dtype=torch.complex64)
        a, _, _ = sim(clean, corruption_factor=0.7, seed=3)
        b, _, _ = sim(clean, corruption_factor=0.7, seed=4)
        assert not torch.equal(a, b)

    def test_seed_none_is_unseeded(self) -> None:
        sim = self._sim()
        clean = torch.randn(1, 1, 32, 32, dtype=torch.complex64)
        a, _, _ = sim(clean, corruption_factor=0.7)
        b, _, _ = sim(clean, corruption_factor=0.7)
        assert not torch.equal(a, b)

    def test_seeding_does_not_leak_into_the_callers_rng(self) -> None:
        """A seeded twin must not perturb dataloader shuffling or dropout."""
        sim = self._sim()
        clean = torch.randn(1, 1, 32, 32, dtype=torch.complex64)

        torch.manual_seed(99)
        expected = torch.randn(4)

        torch.manual_seed(99)
        sim(clean, corruption_factor=0.5, seed=1234)
        after = torch.randn(4)

        assert torch.equal(expected, after), "forward(seed=...) leaked RNG state"

    def test_degrade_at_forwards_the_seed(self) -> None:
        sim = self._sim()
        clean = torch.randn(1, 1, 32, 32, dtype=torch.complex64)
        a = sim.degrade_at(clean, t=5, num_timesteps=10, seed=7)
        b = sim.degrade_at(clean, t=5, num_timesteps=10, seed=7)
        assert torch.equal(a, b)


def test_extensions_taxonomy_cross_reference_is_accurate() -> None:
    """The module docstring cross-references the degradation taxonomy living in
    :mod:`spectramr.infrastructure.physics.degradations` without a count (the ``D1-D20`` and
    ``D1-D28`` labels went stale); the registry count is pinned here."""
    from spectramr.infrastructure.physics.degradations import DEGRADATION_REGISTRY

    assert len(DEGRADATION_REGISTRY) == 70


class TestRegistryDegradationsAreReachable:
    """The simulator used to validate ``progressive_degradations`` against a
    hardcoded 14-name frozenset, so **26 of the 32 originally registered physics
    degradations could not be named from any config** — only sim2rank's sweep
    could reach them. The legal set is now the union of the native axes and
    ``DEGRADATION_REGISTRY``.
    """

    @staticmethod
    def _registry_names() -> set[str]:
        from spectramr.infrastructure.physics.degradations import DEGRADATION_REGISTRY

        return set(DEGRADATION_REGISTRY)

    def test_known_axes_is_the_union_of_both_banks(self) -> None:
        from spectramr.config.schemas.severity_axes import NATIVE_DEGRADATION_AXES
        from spectramr.infrastructure.physics.digital_twin.levels import known_degradation_axes

        known = known_degradation_axes()
        assert known == NATIVE_DEGRADATION_AXES | self._registry_names()
        # The regression this guards: the old set was the native 14 alone.
        assert known > NATIVE_DEGRADATION_AXES

    def test_every_registry_degradation_is_nameable(self) -> None:
        """Each registered op constructs without raising."""
        for name in sorted(self._registry_names()):
            DigitalTwinSimulator(im_size=IM_SIZE, progressive_degradations=[name])

    def test_unknown_name_still_raises(self) -> None:
        """Widening the vocabulary must not weaken the guard (pitfall #15)."""
        with pytest.raises(ValueError, match="Unknown progressive_degradations"):
            DigitalTwinSimulator(im_size=IM_SIZE, progressive_degradations=["b_0"])
        with pytest.raises(ValueError, match="Unknown degradation_ranges"):
            DigitalTwinSimulator(im_size=IM_SIZE, degradation_ranges={"nope": (0.0, 1.0)})

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("progressive_degradations", ["b_0"]),
            ("degradation_ranges", {"b_0": (0.0, 1.0)}),
            ("degradation_schedules", {"b_0": "linear"}),
            ("severity_axes", {"b_0": {"start": 0.0, "end": 1.0}}),
        ],
    )
    def test_direct_construction_refuses_b_0_in_every_field(self, field: str, value) -> None:
        """Direct constructors bypass the audit witness; the owner still guards them."""
        with pytest.raises(ValueError, match="b_0"):
            DigitalTwinSimulator(im_size=IM_SIZE, **{field: value})

    def test_overlapping_names_are_handled_natively_not_twice(self) -> None:
        """Five names live in BOTH banks. The native stage is diffusion-coupled
        and already wired, so it wins; applying the registry copy as well would
        corrupt twice at one severity."""
        from spectramr.config.schemas.severity_axes import NATIVE_DEGRADATION_AXES

        overlap = sorted(NATIVE_DEGRADATION_AXES & self._registry_names())
        assert overlap, "expected a non-empty overlap; the guard is vacuous without it"

        sim = DigitalTwinSimulator(im_size=IM_SIZE, progressive_degradations=[*overlap, "rician"])
        assert sim._registry_degradations == ("rician",), (
            f"native axes {overlap} leaked into the registry pass and would be "
            "applied a second time"
        )

    def test_a_registry_only_axis_changes_the_output(self) -> None:
        """Reachable must mean *applied*, not merely accepted — the difference
        between wiring a knob and advertising one (pitfall #16)."""
        clean = torch.randn(1, 1, *IM_SIZE, dtype=torch.complex64)
        base = DigitalTwinSimulator(im_size=IM_SIZE)
        with_axis = DigitalTwinSimulator(im_size=IM_SIZE, progressive_degradations=["rician"])

        a, _, _ = base.forward(clean, corruption_factor=1.0, seed=11)
        b, _, _ = with_axis.forward(clean, corruption_factor=1.0, seed=11)
        assert not torch.allclose(a, b), (
            "progressive_degradations=['rician'] produced the same output as the "
            "unmodified pipeline, so the registry pass never ran"
        )

    def test_registry_pass_is_deterministic_under_a_seed(self) -> None:
        clean = torch.randn(1, 1, *IM_SIZE, dtype=torch.complex64)
        sim = DigitalTwinSimulator(im_size=IM_SIZE, progressive_degradations=["rician"])
        a, _, _ = sim.forward(clean, corruption_factor=1.0, seed=3)
        b, _, _ = sim.forward(clean, corruption_factor=1.0, seed=3)
        assert torch.equal(a, b)

    def test_registry_pass_preserves_the_complex_dtype_contract(self) -> None:
        """Regression: ``rician`` is intrinsically real, and returning it raw
        broke the pipeline's complex contract with ``ComplexFloat did not match
        Float``. The original phase is re-attached rather than zeroed."""
        clean = torch.randn(1, 1, *IM_SIZE, dtype=torch.complex64)
        for axis in ("rician", "complex_gaussian", "rigid_motion", "t2star_blur"):
            sim = DigitalTwinSimulator(im_size=IM_SIZE, progressive_degradations=[axis])
            out, _, _ = sim.forward(clean, corruption_factor=1.0, seed=5)
            assert out.is_complex(), f"{axis} broke the complex dtype contract"
            assert torch.isfinite(out.real).all() and torch.isfinite(out.imag).all()


class TestSeveritySchedule:
    """The severity ramp reaches the simulator, and does not disturb the default."""

    @staticmethod
    def _sim(**kw):
        from spectramr.config.schemas.physics import DigitalTwinConfig
        from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator

        return DigitalTwinSimulator.from_config(DigitalTwinConfig(**kw), (32, 32))

    def test_the_default_effective_cf_is_bit_identical_to_the_linear_remap(self):
        """Guards every config written before the schedule existed."""
        sim = self._sim()
        for feat in ("motion", "noise", "b0", "b1", "rf_zipper"):
            vmin, vmax = sim.degradation_ranges.get(feat, (0.0, 1.0))
            for cf in (0.0, 0.17, 1 / 3, 0.5, 0.83, 1.0):
                eff = (
                    cf
                    if (not sim.progressive_degradations or feat in sim.progressive_degradations)
                    else 1.0
                )
                expected = vmin + (vmax - vmin) * eff
                assert sim._get_effective_cf(feat, cf).hex() == expected.hex()

    def test_the_schedule_survives_from_config(self):
        """The seam, not the schema. This funnel silently dropped
        progressive_degradations and degradation_ranges once already -- a schema
        test would pass while the simulator ran linear."""
        sim = self._sim(
            progressive_degradations=["motion", "noise"],
            degradation_ranges={"motion": (0.0, 1.0), "noise": (0.0, 1.0)},
            degradation_schedules={"motion": "power_law"},
            degradation_schedule_power=2.0,
        )
        assert sim._get_effective_cf("motion", 0.5) == pytest.approx(0.25)
        assert sim._get_effective_cf("noise", 0.5) == pytest.approx(0.5)

    @pytest.mark.parametrize(
        "schedule", ["linear", "polynomial", "power_law", "exponential", "step"]
    )
    def test_a_degenerate_range_still_pins_theta_under_every_schedule(self, schedule):
        """The invariant a fitted DegradationChain depends on (PR #787): the
        severities it emits are (theta, theta) pairs, and (vmax - vmin) is 0, so no
        ramp shape can move them. Parametrised because 'the maths says so' is
        exactly the kind of inference that stops holding after an edit."""
        sim = self._sim(
            progressive_degradations=["complex_gaussian"],
            degradation_ranges={"complex_gaussian": (0.53, 0.53)},
            degradation_schedule=schedule,
        )
        for cf in (0.0, 0.3, 0.7, 1.0):
            assert sim._get_effective_cf("complex_gaussian", cf) == pytest.approx(0.53)

    def test_severity_at_timestep_agrees_with_what_is_applied(self):
        """A thin wrapper on purpose: a second implementation of the ramp is how a
        scheduled severity and an applied one drift apart."""
        sim = self._sim(
            progressive_degradations=["motion"],
            degradation_ranges={"motion": (0.0, 1.0)},
            degradation_schedules={"motion": "power_law"},
        )
        assert sim.severity_at_timestep("motion", 500, 1001) == sim._get_effective_cf("motion", 0.5)

    def test_the_timestep_ladder_is_inspectable_without_a_forward_pass(self):
        """What a timestep-aware training will apply, before any data moves --
        the counterpart of KSpaceAccelerator.get_acceleration_factor(t)."""
        sim = self._sim(
            progressive_degradations=["motion"],
            degradation_ranges={"motion": (0.0, 1.0)},
            degradation_schedules={"motion": "power_law"},
        )
        ladder = [sim.severity_at_timestep("motion", t, 5) for t in range(5)]
        assert ladder == pytest.approx([0.0, 0.0625, 0.25, 0.5625, 1.0])

    def test_a_single_timestep_is_the_clean_end(self):
        sim = self._sim()
        assert sim.severity_at_timestep("motion", 0, 1) == pytest.approx(0.0)

    def test_zero_timesteps_raises(self):
        with pytest.raises(ValueError, match="num_timesteps must be positive"):
            self._sim().severity_at_timestep("motion", 0, 0)

    def test_direct_construction_rejects_an_unknown_scheduled_axis(self):
        """Half this class's callers bypass the schema (tests, the chain replay,
        the sweeps), and a key nothing looks up is silently inert."""
        from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator

        with pytest.raises(ValueError, match="Unknown degradation_schedules"):
            DigitalTwinSimulator(im_size=(32, 32), degradation_schedules={"not_an_axis": "linear"})


class TestAtAcceleration:
    """``DigitalTwinSimulator.at_acceleration`` (the OOD readout's seam, VF review 2026-09-03)."""

    @staticmethod
    def _sim(**kw) -> DigitalTwinSimulator:
        args = dict(
            im_size=IM_SIZE,
            enable_motion=False,
            snr_range=(100.0, 100.0),
            enable_undersampling=True,
            mask_axis="phase",
            phase_encode_axis=-2,
            acceleration=4.0,
        )
        args.update(kw)
        return DigitalTwinSimulator(**args)

    @staticmethod
    def _sampled_fraction(sim: DigitalTwinSimulator) -> float:
        mask = sim.last_undersampling_mask
        assert mask is not None
        return float(mask.float().mean())

    def test_the_twin_undersamples_at_the_rung_inside_and_at_its_own_rate_outside(self) -> None:
        sim = self._sim()
        img = torch.complex(torch.randn(1, 1, *IM_SIZE), torch.randn(1, 1, *IM_SIZE))
        sim(img)
        in_distribution = self._sampled_fraction(sim)
        with sim.at_acceleration(12.0):
            assert sim.acceleration == 12.0 and sim.enable_undersampling is True
            sim(img)
            out_of_distribution = self._sampled_fraction(sim)
        # 12x keeps fewer lines than 4x; both keep the centre.
        assert out_of_distribution < in_distribution
        assert sim.acceleration == 4.0 and sim.enable_undersampling is True
        assert sim.last_undersampling_mask is None, "the OOD mask must not outlive the pass"

    def test_a_twin_that_never_undersampled_is_switched_on_only_inside(self) -> None:
        sim = self._sim(enable_undersampling=False, acceleration=1.0)
        img = torch.complex(torch.randn(1, 1, *IM_SIZE), torch.randn(1, 1, *IM_SIZE))
        with sim.at_acceleration(8.0):
            sim(img)
            assert sim.last_undersampling_mask is not None
        assert sim.enable_undersampling is False and sim.acceleration == 1.0

    def test_restored_when_the_pass_raises(self) -> None:
        """Planted violation: a failing rung must not leave the twin at 12x."""
        sim = self._sim()
        with pytest.raises(RuntimeError, match="boom"), sim.at_acceleration(12.0):
            raise RuntimeError("boom")
        assert sim.acceleration == 4.0 and sim.enable_undersampling is True

    def test_a_rate_at_or_below_one_is_refused(self) -> None:
        sim = self._sim()
        with pytest.raises(ValueError, match="must exceed 1.0"), sim.at_acceleration(1.0):
            pass

    def test_two_realisable_rungs_build_different_masks(self) -> None:
        """64 lines, 5 ACS lines: 8x and 12.8x keep 8 and 5 lines, each within 5% of its rung."""
        sim = self._sim()
        img = torch.complex(torch.randn(1, 1, *IM_SIZE), torch.randn(1, 1, *IM_SIZE))
        kept = {}
        for rung in (8.0, 12.8):
            with sim.at_acceleration(rung):
                sim(img)
                mask = sim.last_undersampling_mask
                assert mask is not None
                kept[rung] = int(mask.sum())
            assert kept[rung] == kept_line_count(rung, IM_SIZE[0], DEFAULT_CENTER_FRACTION)
            assert abs(IM_SIZE[0] / kept[rung] - rung) / rung <= 0.05
        assert kept[8.0] > kept[12.8]

    def test_a_rung_above_the_cap_is_refused_and_mutates_nothing(self) -> None:
        """Planted violation (the exp_vf_* shape): 16x and 32x both realise the ACS-only 12.8x."""
        sim = self._sim()
        for rung in (16.0, 32.0):
            with (
                pytest.raises(ValueError, match=r"64 lines.*caps at 12\.80x"),
                sim.at_acceleration(rung),
            ):
                pass
            assert sim.acceleration == 4.0 and sim.enable_undersampling is True

    def test_a_training_acceleration_above_the_cap_is_refused_at_construction(self) -> None:
        with pytest.raises(ValueError, match=r"physics\.digital_twin\.acceleration=16"):
            self._sim(acceleration=16.0)
        self._sim(acceleration=16.0, enable_undersampling=False)  # never masks, never checked

    def test_the_cap_reads_the_axis_the_mask_drops(self) -> None:
        """40 rows keep 3 ACS lines (cap 13.3), 64 columns keep 5 (cap 12.8)."""
        rows = self._sim(im_size=(40, 64))
        with rows.at_acceleration(13.0):
            pass
        cols = self._sim(im_size=(40, 64), mask_axis="phase", phase_encode_axis=-1)
        assert cols.undersampling_line_count == 64
        with pytest.raises(ValueError, match="64 lines"), cols.at_acceleration(13.0):
            pass

    def test_center_fraction_moves_the_cap(self) -> None:
        sim = self._sim(center_fraction=0.04)
        assert max_realisable_acceleration(64, 0.04) == 32.0
        img = torch.complex(torch.randn(1, 1, *IM_SIZE), torch.randn(1, 1, *IM_SIZE))
        with sim.at_acceleration(16.0):
            sim(img)
            mask = sim.last_undersampling_mask
            assert mask is not None and int(mask.sum()) == 4

    def test_realised_acceleration_is_the_mask_it_builds(self) -> None:
        kspace = torch.ones(1, 1, 256, 8, dtype=torch.complex64)
        for rate in (6.0, 10.0, 12.0, 16.0, 32.0):
            _, mask = simulate_undersampling(kspace, acceleration=rate, return_mask=True)
            assert realised_acceleration(rate, 256, 0.08) == 256 / int(mask.sum())
        # The defect: above the cap two rates realise the same 12.8x.
        assert realised_acceleration(16.0, 256, 0.08) == realised_acceleration(32.0, 256, 0.08) == 12.8


class TestCenterFractionKnob:
    """``physics.digital_twin.center_fraction``: read, defaulted as before, stamped."""

    def test_the_schema_default_is_the_simulator_default(self) -> None:
        from spectramr.config.schemas.physics import DigitalTwinConfig

        assert DigitalTwinConfig().center_fraction == DEFAULT_CENTER_FRACTION == 0.08

    def test_from_config_passes_it_through(self) -> None:
        from spectramr.config.schemas.physics import DigitalTwinConfig

        dt = DigitalTwinConfig(
            enable_undersampling=True, acceleration=4.0, center_fraction=0.04, mask_axis="phase"
        )
        assert DigitalTwinSimulator.from_config(dt, IM_SIZE, phase_encode_axis=-2).center_fraction == 0.04

    def test_from_config_refuses_an_unrealisable_rung_at_build(self) -> None:
        """Planted violation: the VF arms' [16, 32] at 64 lines fails before any training step."""
        from spectramr.config.schemas.physics import DigitalTwinConfig

        dt = DigitalTwinConfig(
            enabled=True,
            enable_undersampling=True,
            acceleration=4.0,
            ood_acceleration_range=[10.0, 16.0],
            mask_axis="phase",
        )
        with pytest.raises(ValueError, match=r"ood_acceleration_range\[1\]=16"):
            DigitalTwinSimulator.from_config(dt, IM_SIZE, phase_encode_axis=-2)

    def test_it_is_stamped_in_the_provenance_log(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level("INFO"):
            DigitalTwinSimulator(im_size=IM_SIZE, center_fraction=0.05)
        assert any("'center_fraction': 0.05" in r.getMessage() for r in caplog.records)


class TestAtSeverity:
    """``DigitalTwinSimulator.at_severity`` (the held-out-severity readout's seam)."""

    @staticmethod
    def _sim() -> DigitalTwinSimulator:
        return DigitalTwinSimulator(
            im_size=IM_SIZE,
            motion_severity=1.5,
            b0_strength=0.3,
            b1_strength=0.2,
            enable_undersampling=True,
            mask_axis="phase",
            phase_encode_axis=-2,
            acceleration=4.0,
        )

    def test_scales_motion_b0_b1_inside_and_restores_them(self) -> None:
        sim = self._sim()
        with sim.at_severity(2.0):
            assert sim._motion_severity == pytest.approx(3.0)
            assert sim.b0_strength == pytest.approx(0.6)
            assert sim.b1_strength == pytest.approx(0.4)
            assert sim.acceleration == 4.0  # acceleration belongs to at_acceleration
        assert (sim._motion_severity, sim.b0_strength, sim.b1_strength) == (1.5, 0.3, 0.2)

    def test_restored_when_the_pass_raises(self) -> None:
        sim = self._sim()
        with pytest.raises(RuntimeError, match="boom"), sim.at_severity(3.0):
            raise RuntimeError("boom")
        assert (sim._motion_severity, sim.b0_strength, sim.b1_strength) == (1.5, 0.3, 0.2)

    def test_a_multiplier_at_or_below_one_is_refused(self) -> None:
        with pytest.raises(ValueError, match=r"must exceed 1\.0"), self._sim().at_severity(1.0):
            pass

    def test_the_mapping_form_scales_only_the_named_axes(self) -> None:
        from spectramr.config.schemas.enums import TwinSeverityAxis

        sim = self._sim()
        with sim.at_severity({TwinSeverityAxis.B1: 2.0}):
            assert (sim._motion_severity, sim.b0_strength) == (1.5, 0.3)
            assert sim.b1_strength == pytest.approx(0.4)
        assert sim.b1_strength == 0.2


class TestAcquisitionProfileWiring:
    """``physics.digital_twin.acquisition`` reaches the stage-5 registry operators."""

    _AXIS = "b0_geometric_distortion"  # registry-only; its dwell comes from the profile's BW

    @staticmethod
    def _sim(acquisition=None, field_strength_t=3.0):
        from spectramr.config.schemas.physics import DigitalTwinConfig

        cfg = DigitalTwinConfig(
            progressive_degradations=[TestAcquisitionProfileWiring._AXIS],
            acquisition=acquisition,
        )
        return DigitalTwinSimulator.from_config(cfg, (32, 32), field_strength_t=field_strength_t)

    @staticmethod
    def _run(sim):
        x = torch.randn(1, 1, 32, 32, generator=torch.Generator().manual_seed(3)).to(
            torch.complex64
        )
        return sim(x, degradation_only=True, seed=11)[0]

    def test_absent_block_builds_no_profile_and_leaves_output_unchanged(self):
        from spectramr.config.schemas.physics import DigitalTwinConfig

        sim = self._sim()
        assert sim.scanner_profile is None
        legacy = DigitalTwinSimulator.from_config(
            DigitalTwinConfig(progressive_degradations=[self._AXIS]), (32, 32)
        )
        assert torch.equal(self._run(sim), self._run(legacy))

    def test_readout_bandwidth_changes_the_output(self):
        block = {"readout_bw_hz_per_px": 100.0, "sequence": "spin_echo"}
        narrow = self._run(self._sim(block))
        wide = self._run(self._sim({**block, "readout_bw_hz_per_px": 800.0}))
        unconditioned = self._run(self._sim())
        assert not torch.allclose(narrow, wide)
        assert not torch.allclose(narrow, unconditioned)

    def test_profile_b0_is_physics_field_strength_and_block_overrides_preset(self):
        sim = self._sim(
            {"scanner_profile": "m4raw_0.3T", "sequence": "tse", "readout_bw_hz_per_px": 150.0},
            field_strength_t=0.3,
        )
        meta = sim.scanner_profile.to_meta()
        assert meta["name"] == "m4raw_0.3T"
        assert meta["b0_T"] == 0.3
        assert meta["sequence"] == "tse"
        assert meta["readout_bw_hz_per_px"] == 150.0
        assert meta["n_coils"] == 4  # preset default kept

    def test_custom_block_geometry_is_stamped(self):
        sim = self._sim(
            {
                "readout_bw_hz_per_px": 200.0,
                "sequence": "gre",
                "mode": "volume_3d",
                "voxel_mm": (1.0, 1.0, 1.0),
                "line_order": "kz_inner",
            },
            field_strength_t=1.5,
        )
        geom = sim.scanner_profile.to_meta()["geometry"]
        assert geom["mode"] == "volume_3d"
        assert geom["line_order"] == "kz_inner"
        assert sim.scanner_profile.b0_T == 1.5

    def test_block_without_field_strength_raises(self):
        with pytest.raises(ValueError, match="field_strength"):
            self._sim({"readout_bw_hz_per_px": 200.0, "sequence": "gre"}, field_strength_t=None)


class TestAcquisitionProfileOwnsNativeStages:
    """With the block present the profile owns field scale, dwell, shift model and fat shift."""

    _BLOCK: typing.ClassVar[dict] = {"readout_bw_hz_per_px": 200.0, "sequence": "spin_echo"}

    @staticmethod
    def _sim(field_strength_t=3.0, acquisition=None, **kw):
        from spectramr.config.schemas.physics import DigitalTwinConfig

        block = TestAcquisitionProfileOwnsNativeStages._BLOCK if acquisition is None else acquisition
        cfg = DigitalTwinConfig(acquisition=block, **kw)
        return DigitalTwinSimulator.from_config(cfg, (32, 32), field_strength_t=field_strength_t)

    @staticmethod
    def _run(sim):
        x = torch.randn(1, 1, 32, 32, generator=torch.Generator().manual_seed(5)).to(
            torch.complex64
        )
        return sim(x, degradation_only=True, seed=13)[0]

    def test_sequence_changes_the_registry_b0_geometric_distortion(self):
        kw = {"progressive_degradations": ["b0_geometric_distortion"]}
        epi = self._run(self._sim(acquisition={**self._BLOCK, "sequence": "epi"}, **kw))
        spin = self._run(self._sim(**kw))
        assert not torch.allclose(epi, spin)

    @pytest.mark.parametrize(
        "stage",
        [
            {"enable_chemical_shift": True, "progressive_degradations": ["chemical_shift"]},
            {"enable_b0": True, "progressive_degradations": ["b0"]},
            {"enable_b1": True, "progressive_degradations": ["b1"]},
        ],
        ids=["chemical_shift", "b0_phase", "b1"],
    )
    def test_profile_field_strength_changes_the_native_stage(self, stage):
        low = self._run(self._sim(field_strength_t=0.3, **stage))
        high = self._run(self._sim(field_strength_t=3.0, **stage))
        assert not torch.allclose(low, high)

    def test_native_b0_distortion_follows_the_profile_sequence(self):
        kw = {"enable_b0_distortion": True, "progressive_degradations": ["b0_distortion"]}
        spin = self._sim(**kw)
        self._run(spin)
        epi = self._sim(acquisition={**self._BLOCK, "sequence": "epi"}, **kw)
        self._run(epi)
        assert torch.count_nonzero(spin.last_pe_shift_field) == 0
        assert torch.count_nonzero(epi.last_pe_shift_field) > 0

    @pytest.mark.parametrize(
        ("key", "value"), [("b0_dwell_time", 2e-5), ("chemical_shift_hz", 5000.0)]
    )
    def test_a_native_value_contradicting_the_profile_raises(self, key, value):
        with pytest.raises(ValueError, match=key):
            self._sim(**{key: value})

    def test_a_native_value_equal_to_the_profile_derivation_loads(self):
        derived = 1.0 / (200.0 * 32)
        assert self._sim(b0_dwell_time=derived).scanner_profile is not None

    @pytest.mark.parametrize("sequence", ["radial", "spiral"])
    def test_non_cartesian_profile_with_b0_distortion_raises(self, sequence):
        with pytest.raises(ValueError, match="non-Cartesian"):
            self._sim(acquisition={**self._BLOCK, "sequence": sequence}, enable_b0_distortion=True)


# ──────────────────────────────────────────────────────────────────────
# Canonical 5-D layout (B, C, D, H, W) and the acquisition geometry
# ──────────────────────────────────────────────────────────────────────


def _geom(mode: str, **kw):
    from spectramr.infrastructure.physics.degradations.geometry import (
        AcquisitionGeometry,
        AcquisitionMode,
    )

    return AcquisitionGeometry(mode=AcquisitionMode(mode), voxel_mm=kw.pop("voxel_mm", None), **kw)


def _volume(b: int = 2, c: int = 1, d: int = 5, h: int = 8, w: int = 6) -> torch.Tensor:
    g = torch.Generator().manual_seed(4)
    return torch.complex(torch.randn(b, c, d, h, w, generator=g), torch.randn(b, c, d, h, w, generator=g))


_NO_NATIVE: dict = {"enable_motion": False, "enable_b0": False, "enable_b1": False}


class TestCanonicalVolumeLayout:
    """The twin reads 5-D only as (B, C, D, H, W), and only with a declared acquisition mode."""

    def test_5d_without_a_mode_raises(self):
        with pytest.raises(ValueError, match="explicit AcquisitionMode"):
            DigitalTwinSimulator(im_size=(8, 6))(_volume(), degradation_only=True)

    def test_5d_declared_slice_2d_raises(self):
        with pytest.raises(ValueError, match="multislice_2d or volume_3d"):
            DigitalTwinSimulator(im_size=(8, 6))(
                _volume(), degradation_only=True, geometry=_geom("slice_2d")
            )

    def test_4d_with_a_volume_mode_raises(self):
        with pytest.raises(ValueError, match="4-D input"):
            DigitalTwinSimulator(im_size=(8, 6))(
                _volume()[:, :, 0], degradation_only=True, geometry=_geom("multislice_2d")
            )

    def test_per_call_geometry_and_a_profile_together_raise(self):
        from spectramr.infrastructure.physics.scanner_presets import FASTMRI_3T

        sim = DigitalTwinSimulator(im_size=(8, 6), scanner_profile=FASTMRI_3T)
        with pytest.raises(ValueError, match="not both"):
            sim(_volume(), degradation_only=True, geometry=_geom("multislice_2d"))

    def test_multislice_folds_slices_into_the_batch_exactly(self):
        """Native stages see permute(0,2,1,3,4).reshape(B*D, C, H, W) and the result unfolds."""
        x = _volume(b=2, c=1, d=5, h=8, w=6)
        sim = DigitalTwinSimulator(im_size=(8, 6), enable_motion=True, enable_b0=True)
        # 100 dB: the noise level differs (subject vs slice RMS) but is ~1e-5 of the signal.
        kw = {"snr_target": 100.0, "degradation_only": True, "seed": 7}
        out = sim(x, geometry=_geom("multislice_2d"), **kw)[0]
        flat = x.permute(0, 2, 1, 3, 4).reshape(10, 1, 8, 6)
        ref = sim(flat, **kw)[0]
        assert out.shape == x.shape
        assert torch.allclose(out, ref.reshape(2, 5, 1, 8, 6).permute(0, 2, 1, 3, 4), atol=1e-4)

    def test_multislice_receiver_noise_is_referenced_to_the_subject(self):
        """A slice at 1 % of the signal gets the same sigma as its neighbours: one receiver."""
        x = _volume(b=2, c=1, d=3, h=16, w=16)
        x[:, :, 0] *= 0.01
        sim = DigitalTwinSimulator(im_size=(16, 16), **_NO_NATIVE)
        out = sim(x, snr_target=20.0, degradation_only=True, seed=3, geometry=_geom("multislice_2d"))[0]
        noise_rms = (out - x).abs().pow(2).mean(dim=(1, 3, 4)).sqrt()  # (B, D)
        # 20 dB power SNR per subject: total complex noise RMS = signal RMS / 10.
        expected = (x.abs().pow(2).mean(dim=(1, 2, 3, 4)).sqrt() / 10.0)[:, None].expand_as(noise_rms)
        assert torch.allclose(noise_rms, expected, rtol=0.25)

    def test_multislice_snr_per_subject_is_repeated_over_its_slices(self):
        x = _volume(b=2, c=1, d=3, h=16, w=16)
        sim = DigitalTwinSimulator(im_size=(16, 16), **_NO_NATIVE)
        snr = torch.tensor([10.0, 40.0])
        out = sim(x, snr_target=snr, degradation_only=True, seed=3, geometry=_geom("multislice_2d"))[0]
        noise_rms = (out - x).abs().pow(2).mean(dim=(1, 3, 4)).sqrt()  # (B, D)
        assert (noise_rms[0] > 10 * noise_rms[1]).all()

    @pytest.mark.parametrize("shape", [(6,), (2, 1), (3,)])
    def test_multislice_snr_of_another_shape_raises(self, shape):
        sim = DigitalTwinSimulator(im_size=(8, 6), **_NO_NATIVE)
        with pytest.raises(ValueError, match=r"one value per subject \(2,\)"):
            sim(
                _volume(b=2, d=3),
                snr_target=torch.full(shape, 20.0),
                degradation_only=True,
                geometry=_geom("multislice_2d"),
            )

    def test_unfold_broadcasts_only_a_batch_of_one(self):
        from spectramr.infrastructure.physics.digital_twin.levels import _unfold_slices

        assert _unfold_slices(torch.zeros(1, 1, 8, 6), 2, 3).shape == (1, 1, 1, 8, 6)
        assert _unfold_slices(torch.zeros(6, 1, 8, 6), 2, 3).shape == (2, 1, 3, 8, 6)
        with pytest.raises(ValueError, match="cannot unfold batch 4"):
            _unfold_slices(torch.zeros(4, 1, 8, 6), 2, 3)

    def test_fold_then_unfold_is_bit_exact(self):
        from spectramr.infrastructure.physics.digital_twin.levels import (
            _fold_slices,
            _unfold_slices,
        )

        x = _volume()
        folded = _fold_slices(x)
        assert torch.equal(folded[1], x[0, :, 1])  # b-major: sample 0's slices come first
        assert torch.equal(_unfold_slices(folded, x.shape[0], x.shape[2]), x)

    def test_multislice_unfolds_the_clean_target_too(self):
        x = _volume()
        _, _, clean = DigitalTwinSimulator(im_size=(8, 6), **_NO_NATIVE)(
            x, degradation_only=True, geometry=_geom("multislice_2d")
        )
        assert torch.equal(clean, x)

    def test_volume_3d_native_stage_raises_naming_it_and_the_plan(self):
        sim = DigitalTwinSimulator(
            im_size=(8, 6), enable_motion=False, enable_b0=False, enable_b1=True
        )
        with pytest.raises(ValueError, match=r"\['b1'\].*plan_degradation_bank_consolidation"):
            sim(_volume(), degradation_only=True, geometry=_geom("volume_3d"))

    def test_volume_3d_markers_raise(self):
        sim = DigitalTwinSimulator(im_size=(8, 6), **_NO_NATIVE)
        with pytest.raises(ValueError, match="markers"):
            sim(_volume(), degradation_only=False, geometry=_geom("volume_3d"))

    def test_volume_3d_profile_with_a_native_stage_raises_at_build(self):
        from dataclasses import replace

        from spectramr.infrastructure.physics.scanner_presets import FASTMRI_3T

        vol = replace(FASTMRI_3T, geometry=_geom("volume_3d", voxel_mm=(1.0, 1.0, 1.0)))
        with pytest.raises(ValueError, match="volume_3d"):
            DigitalTwinSimulator(im_size=(8, 6), scanner_profile=vol, enable_motion=True)

    def test_native_stage_table_is_every_native_axis_but_the_receiver_noise(self):
        from spectramr.config.schemas.severity_axes import NATIVE_DEGRADATION_AXES
        from spectramr.infrastructure.physics.digital_twin.levels import _NATIVE_STAGE_FLAGS

        assert set(_NATIVE_STAGE_FLAGS) == NATIVE_DEGRADATION_AXES - {"noise"}
        sim = DigitalTwinSimulator()
        assert all(isinstance(getattr(sim, flag), bool) for flag in _NATIVE_STAGE_FLAGS.values())

    def test_volume_3d_receiver_noise_is_one_level_per_volume(self):
        """3-D k-space white noise at the declared SNR against the whole volume's RMS."""
        x = _volume(b=1, c=1, d=4, h=8, w=8)
        sim = DigitalTwinSimulator(im_size=(8, 8), **_NO_NATIVE)
        out = sim(x, snr_target=20.0, degradation_only=True, seed=1, geometry=_geom("volume_3d"))[0]
        noise = out - x
        rms = x.abs().pow(2).mean().sqrt()
        # 20 dB power SNR: total complex noise RMS = signal RMS / 10.
        assert noise.abs().pow(2).mean().sqrt() == pytest.approx(float(rms) / 10.0, rel=0.2)

    @pytest.mark.parametrize("mode", ["multislice_2d", "volume_3d"])
    def test_stage_5_runs_at_5d_with_the_per_call_geometry(self, mode, monkeypatch):
        from spectramr.infrastructure.physics.degradations import registry

        seen = []
        real = registry.apply_degradation

        def spy(name, x, theta, seed=0, **kw):
            seen.append((name, x.dim(), kw.get("geometry"), kw.get("profile")))
            return real(name, x, theta, seed, **kw)

        monkeypatch.setattr(registry, "apply_degradation", spy)
        geom = _geom(mode, voxel_mm=(2.0, 1.0, 1.0))
        sim = DigitalTwinSimulator(im_size=(8, 6), progressive_degradations=["bias"], **_NO_NATIVE)
        out = sim(_volume(), degradation_only=True, seed=2, geometry=geom)[0]
        assert seen == [("bias", 5, geom, None)]
        assert out.shape == _volume().shape

    def test_stage_5_runs_at_5d_with_the_profile(self, monkeypatch):
        from dataclasses import replace

        from spectramr.infrastructure.physics.degradations import registry
        from spectramr.infrastructure.physics.scanner_presets import FASTMRI_3T

        seen = []
        real = registry.apply_degradation

        def spy(name, x, theta, seed=0, **kw):
            seen.append((x.dim(), kw.get("geometry"), kw.get("profile")))
            return real(name, x, theta, seed, **kw)

        monkeypatch.setattr(registry, "apply_degradation", spy)
        prof = replace(FASTMRI_3T, geometry=_geom("multislice_2d", voxel_mm=(2.0, 1.0, 1.0)))
        sim = DigitalTwinSimulator(
            im_size=(8, 6), progressive_degradations=["bias"], scanner_profile=prof, **_NO_NATIVE
        )
        sim(_volume(), degradation_only=True, seed=2)
        assert seen == [(5, None, prof)]


class TestAcquisitionGeometryKnobsReachTheTwin:
    """Ruling 48: every geometry knob of the block changes the twin's output where it is read."""

    _BLOCK: typing.ClassVar[dict] = {"readout_bw_hz_per_px": 200.0, "sequence": "spin_echo"}

    @classmethod
    def _run(cls, axis: str, **block) -> torch.Tensor:
        from spectramr.config.schemas.physics import DigitalTwinConfig

        cfg = DigitalTwinConfig(
            progressive_degradations=[axis],
            acquisition={**cls._BLOCK, **block},
            **_NO_NATIVE,
        )
        sim = DigitalTwinSimulator.from_config(cfg, (8, 6), field_strength_t=3.0)
        return sim(_volume(), snr_target=40.0, degradation_only=True, seed=5)[0]

    @pytest.mark.parametrize("mode", ["multislice_2d", "volume_3d"])
    def test_voxel_mm(self, mode):
        a = self._run("susceptibility", mode=mode, voxel_mm=(1.0, 1.0, 1.0))
        b = self._run("susceptibility", mode=mode, voxel_mm=(4.0, 1.0, 1.0))
        assert not torch.allclose(a, b)

    def test_voxel_mm_in_slice_2d(self):
        # A mm-declared 2-D kernel reads the slice geometry's voxel size (spec.VoxelSliceKernel).
        from spectramr.config.schemas.physics import DigitalTwinConfig

        def run(voxel_mm):
            cfg = DigitalTwinConfig(
                progressive_degradations=["respiratory_motion"],
                acquisition={**self._BLOCK, "mode": "slice_2d", "voxel_mm": voxel_mm},
                **_NO_NATIVE,
            )
            sim = DigitalTwinSimulator.from_config(cfg, (8, 6), field_strength_t=3.0)
            x = _volume()[:, :, 0]
            return sim(x, snr_target=40.0, degradation_only=True, seed=5)[0]

        assert not torch.allclose(run((5.0, 1.0, 1.0)), run((5.0, 4.0, 4.0)))

    def test_slice_thickness_mm(self):
        ms = {"mode": "multislice_2d", "voxel_mm": (4.0, 1.0, 1.0)}
        thin = self._run("susceptibility", **ms, slice_thickness_mm=1.0)
        thick = self._run("susceptibility", **ms, slice_thickness_mm=4.0)
        assert not torch.allclose(thin, thick)

    def test_slice_order(self):
        ms = {"mode": "multislice_2d"}
        a = self._run("translation_drift", **ms, slice_order="interleaved")
        b = self._run("translation_drift", **ms, slice_order="sequential")
        assert not torch.allclose(a, b)

    def test_line_order(self):
        vol = {"mode": "volume_3d"}
        a = self._run("translation_drift", **vol, line_order="linear")
        b = self._run("translation_drift", **vol, line_order="kz_inner")
        assert not torch.allclose(a, b)

    def test_slice_gap_mm_is_refused_since_nothing_reads_it(self):
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="slice_gap_mm"):
            self._run("susceptibility", mode="multislice_2d", slice_gap_mm=1.0)


@pytest.mark.parametrize(
    "first",
    [
        "spectramr.infrastructure.physics.digital_twin.simulator",
        "spectramr.data.plane.project.realistic_degradations",
    ],
)
def test_the_twin_imports_cold_before_the_degradations_package(first: str) -> None:
    # The degradations catalogue imports twin primitives; a cold twin import must not cycle.
    import subprocess
    import sys

    done = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", f"import {first}"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]


class TestSeverityAxes:
    """``severity_axes``: the twin applies the same local θ that Sim2Rank sweeps."""

    _QUIET: typing.ClassVar[dict[str, bool]] = {
        "enable_motion": False,
        "enable_b0": False,
        "enable_b1": False,
    }
    _CART: typing.ClassVar[dict[str, dict[str, object]]] = {
        "cartesian_undersamp": {"start": 2, "end": 16, "schedule": "log"}
    }

    @staticmethod
    def _dense(h: int) -> torch.Tensor:
        # Dense complex noise: no k-space cell is incidentally zero, so the support IS the mask.
        g = torch.Generator().manual_seed(1234)
        return torch.complex(
            torch.randn(1, 1, h, h, generator=g), torch.randn(1, 1, h, h, generator=g)
        )

    def test_twin_and_sweep_agree(self) -> None:
        from spectramr.config.schemas.severity_axes import SeverityAxis
        from spectramr.infrastructure.physics.severity_local import LocalSeverity

        sim = DigitalTwinSimulator(
            im_size=(256, 256),
            progressive_degradations=["cartesian_undersamp"],
            severity_axes=self._CART,
            **self._QUIET,
        )
        local = LocalSeverity.resolve(
            "cartesian_undersamp", SeverityAxis.model_validate(self._CART["cartesian_undersamp"])
        )
        probe = self._dense(256)
        for cf in (0.0, 0.5, 1.0):
            out, _, _ = sim.forward(probe, corruption_factor=cf, seed=7, degradation_only=True)
            kept = float((fft2c(out).abs() > 1e-6).float().mean())
            assert 1.0 / kept == pytest.approx(local.physical(cf), rel=0.12), cf

    def test_overlap_with_degradation_ranges_raises(self) -> None:
        for extra in (
            {"degradation_ranges": {"cartesian_undersamp": (0.2, 1.0)}},
            {"degradation_schedules": {"cartesian_undersamp": "step"}},
        ):
            with pytest.raises(ValueError, match=r"cartesian_undersamp.*one owner"):
                DigitalTwinSimulator(
                    im_size=IM_SIZE,
                    progressive_degradations=["cartesian_undersamp"],
                    severity_axes=self._CART,
                    **extra,
                )

    def test_native_axis_in_severity_axes_raises(self) -> None:
        with pytest.raises(ValueError, match=r"gibbs.*native"):
            DigitalTwinSimulator(
                im_size=IM_SIZE,
                progressive_degradations=["gibbs"],
                severity_axes={"gibbs": {"start": 0.9, "end": 0.5}},
            )

    def test_unknown_axis_raises(self) -> None:
        with pytest.raises(ValueError, match=r"not_an_axis.*DEGRADATION_REGISTRY"):
            DigitalTwinSimulator(im_size=IM_SIZE, severity_axes={"not_an_axis": {"start": 1, "end": 2}})

    def test_axis_the_twin_never_applies_raises(self) -> None:
        with pytest.raises(ValueError, match=r"cartesian_undersamp.*progressive_degradations"):
            DigitalTwinSimulator(
                im_size=IM_SIZE, progressive_degradations=["rician"], severity_axes=self._CART
            )

    def test_raw_kwargs_validated(self) -> None:
        with pytest.raises(ValueError, match=r"valid range"):
            DigitalTwinSimulator(
                im_size=IM_SIZE,
                progressive_degradations=["cartesian_undersamp"],
                severity_axes={"cartesian_undersamp": {"start": 0.5, "end": 4}},
            )
        with pytest.raises(ValueError, match=r"n_steps.*unread"):
            DigitalTwinSimulator(
                im_size=IM_SIZE,
                progressive_degradations=["cartesian_undersamp"],
                severity_axes={"cartesian_undersamp": {"start": 2, "end": 4, "n_steps": 5}},
            )
        with pytest.raises(ValueError, match=r"extra|Extra"):
            DigitalTwinSimulator(
                im_size=IM_SIZE,
                progressive_degradations=["cartesian_undersamp"],
                severity_axes={"cartesian_undersamp": {"start": 2, "end": 4, "bogus": 1}},
            )

    def test_registry_call_receives_local_theta_and_endpoint_kwargs(self, monkeypatch) -> None:
        from spectramr.infrastructure.physics.degradations import registry

        calls: list[tuple[str, float, dict]] = []
        real = registry.apply_degradation

        def spy(axis, x, *, theta, **kwargs):
            calls.append((axis, theta, kwargs))
            return real(axis, x, theta=theta, **kwargs)

        monkeypatch.setattr(registry, "apply_degradation", spy)
        sim = DigitalTwinSimulator(
            im_size=IM_SIZE,
            progressive_degradations=["cartesian_undersamp"],
            severity_axes=self._CART,
            **self._QUIET,
        )
        sim.forward(self._dense(IM_SIZE[0]), corruption_factor=1.0, seed=1, degradation_only=True)
        ((axis, theta, kwargs),) = calls
        assert axis == "cartesian_undersamp" and theta == 1.0 and kwargs["R_max"] == 16.0

    def test_static_axis_holds_the_user_end(self) -> None:
        sim = DigitalTwinSimulator(
            im_size=IM_SIZE, progressive_degradations=["cartesian_undersamp"], severity_axes=self._CART
        )
        sim.progressive_degradations = ["motion"]  # the per-axis visualisation rewrites it at runtime
        assert sim._get_effective_cf("cartesian_undersamp", 0.0) == sim._local[
            "cartesian_undersamp"
        ].native_theta(1.0)

    def test_unconfigured_registry_axis_keeps_its_range_floor(self) -> None:
        sim = DigitalTwinSimulator(
            im_size=IM_SIZE,
            progressive_degradations=["cartesian_undersamp", "rician"],
            severity_axes=self._CART,
            degradation_ranges={"rician": (0.3, 0.9)},
        )
        assert sim._get_effective_cf("rician", 0.0) == pytest.approx(0.3)
        assert sim._get_effective_cf("cartesian_undersamp", 0.0) == pytest.approx(1.0 / 15.0)

    @pytest.mark.parametrize("cf", [0.0, 0.3, 1.0])
    def test_empty_severity_axes_is_bit_identical(self, cf: float) -> None:
        clean = self._dense(IM_SIZE[0])
        kw = {"im_size": IM_SIZE, "progressive_degradations": ["rician", "cartesian_undersamp"]}
        a, _, _ = DigitalTwinSimulator(**kw).forward(clean, corruption_factor=cf, seed=4)
        b, _, _ = DigitalTwinSimulator(**kw, severity_axes={}).forward(
            clean, corruption_factor=cf, seed=4
        )
        assert torch.equal(a, b)

    def test_provenance_records_the_physical_range(self) -> None:
        sim = DigitalTwinSimulator(
            im_size=IM_SIZE, progressive_degradations=["cartesian_undersamp"], severity_axes=self._CART
        )
        record = sim.severity_axes_provenance()["cartesian_undersamp"]
        assert (record["start"], record["end"], record["schedule"]) == (2.0, 16.0, "log")
        assert DigitalTwinSimulator(im_size=IM_SIZE).severity_axes_provenance() == {}

    def test_profile_that_overrides_the_range_raises(self) -> None:
        from spectramr.config.schemas.physics import DigitalTwinConfig

        axis = "b0_geometric_distortion"  # the profile's condition sets b0_strength
        dt = DigitalTwinConfig(
            progressive_degradations=[axis],
            acquisition={"readout_bw_hz_per_px": 100.0, "sequence": "spin_echo"},
            severity_axes={axis: {"start": 0.0, "end": 0.5}},
        )
        with pytest.raises(ValueError, match=r"scanner profile.*b0_strength.*b0_geometric"):
            DigitalTwinSimulator.from_config(dt, (32, 32), field_strength_t=3.0)

    def test_profile_without_a_range_still_builds(self) -> None:
        from spectramr.infrastructure.physics.scanner_presets import M4RAW_03T

        sim = DigitalTwinSimulator(
            im_size=IM_SIZE,
            progressive_degradations=["b0_geometric_distortion", "cartesian_undersamp"],
            severity_axes=self._CART,
            scanner_profile=M4RAW_03T,
        )
        assert sim.severity_axes_provenance()["cartesian_undersamp"]["end"] == 16.0

    def test_from_config_forwards_severity_axes(self) -> None:
        from spectramr.config.schemas.physics import DigitalTwinConfig

        dt = DigitalTwinConfig(progressive_degradations=["cartesian_undersamp"], severity_axes=self._CART)
        sim = DigitalTwinSimulator.from_config(dt, IM_SIZE)
        assert sim.severity_axes_provenance()["cartesian_undersamp"]["end"] == 16.0


def test_twin_refuses_a_slice_of_another_size_at_entry() -> None:
    twin = DigitalTwinSimulator(im_size=(16, 16))
    x = torch.complex(torch.rand(1, 1, 24, 24), torch.zeros(1, 1, 24, 24))
    with pytest.raises(ValueError, match="im_size"):
        twin(x, seed=0)


def test_degradation_only_with_native_stages_off_still_runs_at_any_size() -> None:
    from spectramr.infrastructure.physics.digital_twin.levels import _NATIVE_STAGE_FLAGS

    twin = DigitalTwinSimulator(im_size=(16, 16))
    for flag in _NATIVE_STAGE_FLAGS.values():
        setattr(twin, flag, False)
    x = torch.complex(torch.rand(1, 1, 24, 24), torch.zeros(1, 1, 24, 24))
    out = twin(x, seed=0, degradation_only=True)
    assert out[0].shape == (1, 1, 24, 24)


class TestIsolated:
    """``isolated(axis)`` applies one axis alone; listing it alone left the rest static at 1.0."""

    _AXES = ("motion", "b0", "noise", "undersampling", "complex_gaussian")

    @staticmethod
    def _twin() -> DigitalTwinSimulator:
        return DigitalTwinSimulator(
            im_size=(16, 16),
            enable_motion=True,
            enable_b0=True,
            enable_undersampling=True,
            acceleration=4.0,
            mask_axis="y",
            progressive_degradations=list(TestIsolated._AXES),
            degradation_ranges=dict.fromkeys(TestIsolated._AXES, (0.1, 1.0)),
        )

    @staticmethod
    def _state(twin: DigitalTwinSimulator) -> dict[str, object]:
        return {
            k: (list(v) if isinstance(v, list) else v)
            for k, v in vars(twin).items()
            if not isinstance(v, (dict, torch.Tensor))
        }

    @pytest.mark.parametrize("axis", _AXES)
    def test_only_the_isolated_axis_is_applied_at_its_schedule_value(self, axis: str) -> None:
        twin = self._twin()
        combined = {a: twin._get_effective_cf(a, 0.5) for a in self._AXES}
        with twin.isolated(axis):
            got = {a: twin._get_effective_cf(a, 0.5) for a in self._AXES}
        assert got == {a: (combined[a] if a == axis else 0.0) for a in self._AXES}

    def test_registry_bank_is_narrowed_to_the_isolated_axis(self) -> None:
        twin = self._twin()
        with twin.isolated("motion"):
            assert twin._registry_degradations == ()
        with twin.isolated("complex_gaussian"):
            assert twin._registry_degradations == ("complex_gaussian",)
        assert twin._registry_degradations == ("complex_gaussian",)

    def test_state_is_restored_exactly_after_normal_exit(self) -> None:
        twin = self._twin()
        before = self._state(twin)
        with twin.isolated("b0"):
            assert self._state(twin) != before
        assert self._state(twin) == before

    def test_state_is_restored_exactly_after_an_exception(self) -> None:
        twin = self._twin()
        before = self._state(twin)
        with pytest.raises(RuntimeError, match="boom"), twin.isolated("motion"):
            raise RuntimeError("boom")
        assert self._state(twin) == before

    @pytest.mark.parametrize(
        ("axis", "match"),
        [
            ("banana", "Unknown"),
            ("gibbs", "disabled"),  # native, enable_gibbs off
            ("rician", "disabled"),  # registry axis not listed in progressive_degradations
        ],
    )
    def test_unknown_or_disabled_axis_raises_without_mutating(self, axis: str, match: str) -> None:
        twin = self._twin()
        before = self._state(twin)
        with pytest.raises(ValueError, match=match), twin.isolated(axis):
            pass
        assert self._state(twin) == before

    def test_nested_isolation_raises(self) -> None:
        twin = self._twin()
        with (
            twin.isolated("motion"),
            pytest.raises(ValueError, match="already isolated"),
            twin.isolated("b0"),
        ):
            pass
        assert twin._isolated_axis is None


class TestRealisedLevels:
    """``realised_levels`` records the levels the training forward applies, not the nominal ones."""

    @staticmethod
    def _twin() -> DigitalTwinSimulator:
        # A (0.5, 0.5) range draws the mask at 1 + 3 * 0.5 = 2.5, not the nominal 4.
        return DigitalTwinSimulator(
            im_size=IM_SIZE,
            enable_motion=False,
            enable_b0=False,
            enable_b1=True,
            b1_strength=0.2,
            enable_undersampling=True,
            acceleration=4.0,
            mask_axis="y",
            progressive_degradations=["undersampling", "b1"],
            degradation_ranges={"undersampling": (0.5, 0.5), "b1": (0.25, 0.75)},
        )

    def test_training_rate_is_drawn_through_the_effective_cf(self) -> None:
        und = self._twin().realised_levels()["undersampling"]
        assert und["nominal_acceleration"] == 4.0 and und["drawn"] == 2.5
        assert und["realised"] == realised_acceleration(2.5, 64, DEFAULT_CENTER_FRACTION)
        assert und["kept_lines"] == kept_line_count(2.5, 64, DEFAULT_CENTER_FRACTION)
        assert (und["n_lines"], und["mask_axis"], und["mask_dim"]) == (64, "y", -2)

    def test_realised_rate_is_the_mask_forward_builds(self) -> None:
        twin = self._twin()
        twin(torch.ones(1, 1, *IM_SIZE, dtype=torch.complex64), seed=0)
        kept = int(twin.last_undersampling_mask.sum())
        assert twin.realised_levels()["undersampling"]["kept_lines"] == kept

    def test_per_axis_effective_cf_at_the_training_operating_point(self) -> None:
        rec = self._twin().realised_levels()
        assert rec["operating_point"] == {"corruption_factor": 1.0}
        assert rec["axes"]["b1"] == {
            "enabled": True,
            "knob": "b1_strength",
            "nominal": 0.2,
            "effective_cf": 0.75,
        }
        assert rec["axes"]["motion"]["enabled"] is False
        assert rec["axes"]["motion"]["effective_cf"] is None
        # Unlisted while the list is non-empty: held static at full strength.
        assert rec["axes"]["noise"]["effective_cf"] == 1.0

    def test_ood_rungs(self) -> None:
        rec = self._twin().realised_levels(ood_accelerations=[6.0])
        assert rec["ood_accelerations"] == [
            {
                "nominal": 6.0,
                "drawn": 3.5,
                "realised": realised_acceleration(3.5, 64, DEFAULT_CENTER_FRACTION),
                "kept_lines": kept_line_count(3.5, 64, DEFAULT_CENTER_FRACTION),
            }
        ]
        assert "held_out_severities" not in rec
        assert "ood_accelerations" not in self._twin().realised_levels()

    def test_record_is_strict_json(self) -> None:
        import json

        json.dumps(self._twin().realised_levels(ood_accelerations=[6.0]), allow_nan=False)


class TestOneDefaultTable:
    """``DigitalTwinConfig`` is the only table of twin level defaults."""

    # Constructor defaults that differed from the schema before the tables were merged.
    MOVED = (
        "progressive_degradations",
        "degradation_ranges",
        "acceleration",
        "gibbs_truncation",
        "enable_motion",
        "enable_b0",
        "enable_b1",
    )

    @staticmethod
    def _schema_backed() -> list[str]:
        import inspect

        from spectramr.config.schemas.physics import DigitalTwinConfig

        params = inspect.signature(DigitalTwinSimulator.__init__).parameters
        return [n for n in params if n in DigitalTwinConfig.model_fields]

    @staticmethod
    def _attr(sim: DigitalTwinSimulator, name: str) -> object:
        stored = {
            "motion_severity": lambda: sim._motion_severity,
            "severity_axes": sim.severity_axes_provenance,
            "mask_axis": lambda: sim.undersampling_line_axis,
        }
        return stored[name]() if name in stored else getattr(sim, name)

    def test_no_argument_twin_equals_the_schema_default_twin(self) -> None:
        from spectramr.config.schemas.physics import DigitalTwinConfig

        bare = DigitalTwinSimulator(im_size=(32, 32))
        schema = DigitalTwinSimulator.from_config(DigitalTwinConfig(), (32, 32))
        names = self._schema_backed()
        assert set(self.MOVED) <= set(names)
        differ = {
            n: (self._attr(bare, n), self._attr(schema, n))
            for n in names
            if self._attr(bare, n) != self._attr(schema, n)
        }
        assert differ == {}
        assert bare.snr_range == schema.snr_range
        assert bare.realised_levels() == schema.realised_levels()

    def test_from_config_carries_no_default_copies(self) -> None:
        import ast
        import inspect
        import textwrap

        tree = ast.parse(textwrap.dedent(inspect.getsource(DigitalTwinSimulator.from_config)))
        copies = [
            ast.unparse(node)
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) == 3
        ]
        assert copies == []

    def test_from_config_rejects_a_block_missing_a_field(self) -> None:
        from types import SimpleNamespace

        from spectramr.config.schemas.physics import DigitalTwinConfig

        partial = DigitalTwinConfig().model_dump()
        del partial["motion_severity"]
        with pytest.raises(AttributeError, match="motion_severity"):
            DigitalTwinSimulator.from_config(SimpleNamespace(**partial), (32, 32))

    def test_live_cold_diffusion_arm_declares_every_moved_knob(self) -> None:
        from pathlib import Path

        import yaml

        root = Path(__file__).resolve().parents[4]
        arm = root / "experiments/inprogress/cold_diffusion/experiment_12_image_cold_diffusion.yaml"
        kwargs = yaml.safe_load(arm.read_text())["model"]["model_kwargs"]["digital_twin_kwargs"]
        assert set(self.MOVED) <= set(kwargs)

    def test_sim2rank_sweeps_declare_every_moved_knob(self) -> None:
        import inspect

        pytest.importorskip("scripts.sim2rank.degradation")  # not in the public export
        from scripts.sim2rank.degradation import AXIS_CONFIGS, _build_simulator

        combined = inspect.getsource(_build_simulator)
        assert all(f"{name}=" in combined for name in self.MOVED)
        for axis, cfg in AXIS_CONFIGS.items():
            assert set(self.MOVED) <= set(cfg), axis


def test_outer_line_count_spends_the_acs_lines_from_the_acceleration_budget() -> None:
    """Issue #246: the ACS centre counts toward R = H / acquired lines."""
    H, n_center, R = 256, 24, 8.0
    assert outer_line_count(H, n_center, R) + n_center == H / R


class TestMagicAngleBatch:
    """Each sample owns a fixed block of draws, so batching cannot couple samples."""

    @staticmethod
    def _disks(radii: tuple[float, ...], size: int = 48) -> torch.Tensor:
        ax = torch.linspace(-1, 1, size)
        yy, xx = torch.meshgrid(ax, ax, indexing="ij")
        disks = [((xx**2 + yy**2) < r * r).to(torch.complex64) for r in radii]
        return torch.stack(disks).unsqueeze(1)

    def _run(self, x: torch.Tensor, seed: int = 0) -> torch.Tensor:
        torch.manual_seed(seed)
        return simulate_magic_angle(x, x.shape[-2:], collagen_fraction=0.3)

    def test_prefix_of_a_batch_matches_the_smaller_batch(self) -> None:
        x = self._disks((0.9, 0.5, 0.7, 0.3))
        assert torch.equal(self._run(x)[:2], self._run(x[:2]))

    def test_changing_one_sample_leaves_the_others_unchanged(self) -> None:
        x = self._disks((0.9, 0.5, 0.7, 0.3))
        alt = x.clone()
        alt[0] = self._disks((0.2,))[0]
        assert torch.equal(self._run(x)[1:], self._run(alt)[1:])

    def test_patches_stay_inside_the_support(self) -> None:
        x = self._disks((0.6, 0.4))
        y = self._run(x)
        assert ((y != x) & (x == 0)).sum() == 0
        assert ((y != x).flatten(1).sum(1) > 0).all()


class TestElasticMotionBatch:
    """Each sample owns a fixed block of draws, so batching cannot couple samples."""

    @staticmethod
    def _field(k: torch.Tensor, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        torch.manual_seed(seed)
        d: dict[str, torch.Tensor] = {}
        out = simulate_elastic_motion(k, k.shape[-2:], displacement_out=d)
        return out, d["px"]

    @staticmethod
    def _k(batch: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(3)
        return torch.complex(
            torch.randn(batch, 1, 24, 24, generator=g), torch.randn(batch, 1, 24, 24, generator=g)
        )

    def test_prefix_of_a_batch_matches_the_smaller_batch(self) -> None:
        k = self._k(4)
        big_out, big = self._field(k)
        for n in (1, 2):
            out, px = self._field(k[:n])
            assert torch.equal(big[:n], px)
            assert torch.equal(big_out[:n], out)

    def test_changing_one_sample_leaves_the_others_unchanged(self) -> None:
        k = self._k(4)
        alt = k.clone()
        alt[0] = self._k(1)[0] * 2
        out, px = self._field(k)
        alt_out, alt_px = self._field(alt)
        assert torch.equal(px, alt_px)
        assert torch.equal(out[1:], alt_out[1:])

    @pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
    def test_supports_both_complex_dtypes(self, dtype: torch.dtype) -> None:
        out, _ = self._field(self._k(2).to(dtype))
        assert torch.isfinite(out).all()
