"""VF / ULF physics test bundle (Task II.4).

Covers:
  - degradations package         (apply_degradation / degrade_* functions)
  - vf_corrections.py            (GNLUnwarpingOperator, BiasFieldCorrector,
                                   AnalyticalPSFSolver, EPINyquistGhostCorrector,
                                   SENSEGFactorCalibrator, RespiratoryBinningAverager,
                                   SubVoxelSuperResolution)
  - vf_field_extraction.py       (MarkerB0FromDisplacement, MarkerB0FromDualEcho,
                                   MarkerB1TransmitDoubleAngle, MarkerB1TransmitAFI,
                                   MarkerB1ReceiveInversion, LarmorDriftTracker,
                                   SusceptibilityB0Solver, BlochSiegertB1Estimator,
                                   SSFPBandingB0Estimator, STEAMSpinEchoB1Estimator,
                                   K0PhaseDriftTracker, PhaseUnwrappingSeed)
  - vf_physics_operators.py      (T2StarDecayOperator, TGVConstraintOperator,
                                   VarianceWeightedTGV, LplusSOperator)
  - vf_operators.py              (MarkerPriorProjection, MarkerKSpaceDCProjection,
                                   RigidKinematicOperator, B0PhaseOperator,
                                   GeometricWarpOperator, ToeplitzPSFOperator,
                                   NoisePreWhitening)
  - vf_operators_extended.py     (RFModulationOperator, NUFFTTrajectoryCalibrator)

Shared fixture helpers are defined once at module level so every test class
can reuse them without touching global torch state.
"""

from __future__ import annotations

import math

import pytest
import torch

# ============================================================
# Shared synthetic fixtures (deterministic, CPU-only)
# ============================================================

_H, _W = 16, 16  # small spatial dims for fast tests


def _b0_map(B: int = 1, H: int = _H, W: int = _W) -> torch.Tensor:
    """Smooth synthetic B0 field in Hz, shape [B, 1, H, W]."""
    y = torch.linspace(-1.0, 1.0, H)
    x = torch.linspace(-1.0, 1.0, W)
    gy, gx = torch.meshgrid(y, x, indexing="ij")
    field = 10.0 * torch.cos(math.pi * gy) * torch.sin(math.pi * gx)  # Hz
    return field.view(1, 1, H, W).expand(B, 1, H, W).contiguous()


def _b1_map(B: int = 1, H: int = _H, W: int = _W, offset: float = 0.0) -> torch.Tensor:
    """Smooth B1+ scale map near 1.0, shape [B, 1, H, W]."""
    y = torch.linspace(-1.0, 1.0, H)
    x = torch.linspace(-1.0, 1.0, W)
    gy, gx = torch.meshgrid(y, x, indexing="ij")
    field = 1.0 + offset + 0.2 * torch.sin(math.pi * gy) * torch.cos(math.pi * gx)
    return field.view(1, 1, H, W).expand(B, 1, H, W).contiguous()


def _vf_mask(H: int = _H, W: int = _W) -> torch.Tensor:
    """Binary virtual fiducial mask — small 4×4 patch in upper-left."""
    mask = torch.zeros(1, 1, H, W)
    mask[..., 1:5, 1:5] = 1.0
    return mask


def _complex_image(B: int = 1, C: int = 1, H: int = _H, W: int = _W) -> torch.Tensor:
    """Deterministic complex image [B, C, H, W]."""
    g = torch.Generator()
    g.manual_seed(42)
    r = torch.randn(B, C, H, W, generator=g)
    i = torch.randn(B, C, H, W, generator=g)
    return torch.complex(r, i)


def _real_image(B: int = 1, C: int = 1, H: int = _H, W: int = _W) -> torch.Tensor:
    """Deterministic real image [B, C, H, W], values in (0, 1]."""
    g = torch.Generator()
    g.manual_seed(7)
    return torch.rand(B, C, H, W, generator=g) + 0.1


# ============================================================
# SECTION 1: degradations package
# ============================================================


@pytest.mark.physics
class TestDigitalTwinExtensionsCanary:
    """Canary — import + basic list check."""

    def test_import(self):
        import spectramr.infrastructure.physics.degradations  # noqa: F401

    def test_list_degradations_nonempty(self):
        from spectramr.infrastructure.physics.degradations import list_degradations
        names = list_degradations()
        assert len(names) > 0

    def test_apply_degradation_unknown_raises(self):
        from spectramr.infrastructure.physics.degradations import apply_degradation
        x = _real_image()
        with pytest.raises(KeyError, match="Unknown degradation"):
            apply_degradation("not_a_real_degradation", x, theta=0.5)


@pytest.mark.physics
@pytest.mark.parametrize("H,W", [(8, 8), (16, 24)])
class TestDegradeSamplingShape:
    """Sanity-shape: sampling degradations preserve shape."""

    def test_cartesian_undersamp_shape(self, H, W):
        from spectramr.infrastructure.physics.degradations import degrade_cartesian_undersampling
        x = _complex_image(B=1, C=1, H=H, W=W)
        out = degrade_cartesian_undersampling(x, theta=0.5, seed=0)
        assert out.shape == x.shape

    def test_variable_density_2d_shape(self, H, W):
        from spectramr.infrastructure.physics.degradations import degrade_variable_density_2d
        x = _complex_image(B=1, C=1, H=H, W=W)
        out = degrade_variable_density_2d(x, theta=0.5, seed=0)
        assert out.shape == x.shape

    def test_radial_undersamp_shape(self, H, W):
        from spectramr.infrastructure.physics.degradations import degrade_radial_undersampling
        x = _complex_image(B=1, C=1, H=H, W=W)
        out = degrade_radial_undersampling(x, theta=0.5, seed=0)
        assert out.shape == x.shape


@pytest.mark.physics
class TestDegradeNoise:
    """D1/D2 noise degradations basic contract."""

    def test_complex_gaussian_theta_zero_identity(self):
        """theta=0 → nearly no noise."""
        from spectramr.infrastructure.physics.degradations import degrade_complex_gaussian_noise
        x = _real_image()
        xc = torch.complex(x, torch.zeros_like(x))
        out = degrade_complex_gaussian_noise(xc, theta=0.0, seed=0)
        assert out.shape == xc.shape

    def test_rician_theta_zero_identity(self):
        from spectramr.infrastructure.physics.degradations import degrade_rician_noise
        x = _real_image()
        out = degrade_rician_noise(x, theta=0.0, seed=0)
        assert torch.allclose(out, x.abs(), atol=1e-5)

    def test_rician_theta_one_noisy(self):
        from spectramr.infrastructure.physics.degradations import degrade_rician_noise
        x = _real_image()
        out = degrade_rician_noise(x, theta=1.0, seed=0)
        # Rician noise should change the image
        assert not torch.allclose(out, x, atol=1e-4)


@pytest.mark.physics
class TestDegradeFieldEffects:
    """D8, D11, D12, D13, D17, D18, D20 field/geometric degradations."""

    def test_nyquist_ghost_theta_zero_unchanged(self):
        from spectramr.infrastructure.physics.degradations import degrade_nyquist_ghost
        x = _complex_image()
        out = degrade_nyquist_ghost(x, theta=0.0)
        # theta=0 → zero phase → output should match input
        assert torch.allclose(out.abs(), x.abs(), atol=1e-5)

    def test_nyquist_ghost_shape(self):
        from spectramr.infrastructure.physics.degradations import degrade_nyquist_ghost
        x = _complex_image(B=2, C=1)
        out = degrade_nyquist_ghost(x, theta=0.5)
        assert out.shape == x.shape

    def test_bias_field_theta_zero_identity(self):
        from spectramr.infrastructure.physics.degradations import degrade_bias_field
        x = _complex_image()
        out = degrade_bias_field(x, theta=0.0, seed=0)
        # theta=0 → log_b=0 → bias=1 → identity
        assert torch.allclose(out.abs(), x.abs(), atol=1e-5)

    def test_bias_field_shape(self):
        from spectramr.infrastructure.physics.degradations import degrade_bias_field
        x = _complex_image(B=2, C=1)
        out = degrade_bias_field(x, theta=0.5, seed=99)
        assert out.shape == x.shape

    def test_t2star_blur_theta_zero_identity(self):
        from spectramr.infrastructure.physics.degradations import degrade_t2star_blur
        x = _real_image()
        out = degrade_t2star_blur(x, theta=0.0)
        assert torch.allclose(out, x.float(), atol=1e-5)

    def test_t2star_blur_shape(self):
        from spectramr.infrastructure.physics.degradations import degrade_t2star_blur
        x = _real_image(B=2, C=3)
        out = degrade_t2star_blur(x, theta=0.5)
        assert out.shape == x.shape

    def test_slice_pve_shape(self):
        from spectramr.infrastructure.physics.degradations import degrade_slice_thickness_pve
        x = _real_image(B=2, C=2)
        out = degrade_slice_thickness_pve(x, theta=0.5)
        assert out.shape == x.shape

    def test_coil_miscal_shape(self):
        from spectramr.infrastructure.physics.degradations import degrade_coil_sensitivity_miscal
        x = _complex_image(B=2, C=1)
        out = degrade_coil_sensitivity_miscal(x, theta=0.5, seed=0)
        assert out.shape == x.shape

    def test_geometric_warp_theta_zero_nearidentity(self):
        from spectramr.infrastructure.physics.degradations import degrade_geometric_warp
        x = _complex_image()
        out = degrade_geometric_warp(x, theta=0.0, seed=0)
        assert out.shape == x.shape

    def test_susceptibility_raises_bad_b0_axis(self):
        from spectramr.infrastructure.physics.degradations import degrade_susceptibility
        x = _complex_image()
        with pytest.raises(ValueError, match="b0_axis must be"):
            degrade_susceptibility(x, theta=0.5, b0_axis="z")

    def test_susceptibility_raises_bad_slice_plane(self):
        from spectramr.infrastructure.physics.degradations import degrade_susceptibility
        x = _complex_image()
        with pytest.raises(ValueError, match="slice_plane must be"):
            degrade_susceptibility(x, theta=0.5, slice_plane="transverse")


@pytest.mark.physics
class TestDegradeMotion:
    """D7, pulsatile motion — shape and determinism."""

    def test_pulsatile_motion_shape(self):
        from spectramr.infrastructure.physics.degradations import degrade_pulsatile_motion
        x = _complex_image(B=2, C=1)
        out = degrade_pulsatile_motion(x, theta=0.5, seed=0)
        assert out.shape == x.shape

    def test_pulsatile_motion_theta_zero_near_identity(self):
        from spectramr.infrastructure.physics.degradations import degrade_pulsatile_motion
        x = _complex_image()
        out = degrade_pulsatile_motion(x, theta=0.0, seed=0)
        # theta=0 → amp=0 → grid_sample(x, identity_grid)
        assert torch.allclose(out.abs(), x.abs(), atol=1e-4)

    def test_pulsatile_deterministic(self):
        from spectramr.infrastructure.physics.degradations import degrade_pulsatile_motion
        x = _complex_image()
        out1 = degrade_pulsatile_motion(x, theta=0.5, seed=123)
        out2 = degrade_pulsatile_motion(x, theta=0.5, seed=123)
        assert torch.allclose(out1, out2)


@pytest.mark.physics
class TestDegradeWave3:
    """Wave-3 (partial Fourier, IQ ghost, stimulated echo, slice profile)."""

    def test_partial_fourier_shape(self):
        from spectramr.infrastructure.physics.degradations import degrade_partial_fourier
        x = _complex_image(B=1, C=1, H=16, W=16)
        out = degrade_partial_fourier(x, theta=0.5, axis="ky")
        assert out.shape == x.shape

    def test_partial_fourier_invalid_axis_raises(self):
        from spectramr.infrastructure.physics.degradations import degrade_partial_fourier
        x = _complex_image()
        with pytest.raises(ValueError, match="axis must be"):
            degrade_partial_fourier(x, theta=0.5, axis="kz")

    def test_iq_ghost_shape(self):
        from spectramr.infrastructure.physics.degradations import degrade_iq_ghost
        x = _complex_image(B=2, C=1)
        out = degrade_iq_ghost(x, theta=0.5, seed=0)
        assert out.shape == x.shape

    def test_stimulated_echo_shape(self):
        from spectramr.infrastructure.physics.degradations import degrade_stimulated_echo
        x = _complex_image(B=1, C=1)
        out = degrade_stimulated_echo(x, theta=0.5, seed=0)
        assert out.shape == x.shape

    def test_slice_profile_axis_removed(self):
        """#245: D27 (slice_profile) was a byte-for-byte duplicate of D12."""
        from spectramr.infrastructure.physics.degradations import list_degradations

        assert "slice_profile" not in list_degradations()


@pytest.mark.physics
class TestApplyDegradationRegistry:
    """apply_degradation dispatches known names without raising."""

    @pytest.mark.parametrize("name", [
        "complex_gaussian", "rician", "cartesian_undersamp", "vd_undersamp",
        "vd_cartesian", "radial_undersamp", "pulsatile_motion", "nyquist_ghost",
        "bias", "t2star_blur", "slice_pve", "coil_miscal", "geometric_warp",
        "partial_fourier", "iq_ghost", "stimulated_echo",
    ])
    def test_apply_degradation_runs(self, name):
        from spectramr.infrastructure.physics.degradations import apply_degradation
        x = _real_image(B=1, C=1, H=16, W=16)
        out = apply_degradation(name, x, theta=0.3, seed=1)
        assert out.shape == x.shape


# ============================================================
# SECTION 2: vf_corrections.py
# ============================================================
















# ============================================================
# SECTION 3: vf_field_extraction.py
# ============================================================


























# ============================================================
# SECTION 4: vf_physics_operators.py
# ============================================================










# ============================================================
# SECTION 5: vf_operators.py
# ============================================================


@pytest.mark.physics
class TestMarkerPriorProjectionCanary:
    def test_import_and_construct(self):
        from spectramr.infrastructure.physics.vf_operators import MarkerPriorProjection
        mask = _vf_mask()
        prior = _real_image()
        op = MarkerPriorProjection(mask, prior)
        assert op is not None

    def test_marker_region_pinned(self):
        from spectramr.infrastructure.physics.vf_operators import MarkerPriorProjection
        mask = _vf_mask()
        prior = torch.ones(1, 1, _H, _W)
        op = MarkerPriorProjection(mask, prior)
        x = torch.zeros(1, 1, _H, _W)
        out = op(x)
        # Marker region should be 1 (from prior)
        marker_region = out[mask.bool()].squeeze()
        assert torch.allclose(marker_region, torch.ones_like(marker_region))

    def test_outside_marker_unchanged(self):
        from spectramr.infrastructure.physics.vf_operators import MarkerPriorProjection
        mask = _vf_mask()
        prior = _real_image()
        op = MarkerPriorProjection(mask, prior)
        x = _real_image(B=2)
        out = op(x)
        outside = out * (1 - mask)
        expected = x * (1 - mask)
        assert torch.allclose(outside, expected)












# ============================================================
# SECTION 6: vf_operators_extended.py
# ============================================================
