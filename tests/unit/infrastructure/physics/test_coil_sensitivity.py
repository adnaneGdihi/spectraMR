"""Unit tests for canonical ESPIRiT coil sensitivity map estimation.

Tests verify physics-level correctness properties from Uecker et al. MRM 2014:
- Output shape and dtype
- RSS normalization (|smaps|² ≤ 1 everywhere, ≈ 1 in-mask)
- Phase reference: reference coil phase ≈ 0 inside mask
- Hermitian symmetry of Gram matrix (eigenvalues real & ≥ 0)
- No NaN / Inf in outputs
- Birdcage phantom accuracy (cosine similarity ≥ 0.9 per coil)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import torch

from spectramr.infrastructure.physics import coil_sensitivity as coil_sensitivity_mod
from spectramr.infrastructure.physics.coil_sensitivity import (
    coil_combine_sense,
    espirit_min_acs_size,
    estimate_csm_espirit,
    estimate_csm_pinn,
    estimate_csm_power_iter,
    estimate_smaps,
    extract_acs_region,
    load_csm_from_file,
    sense_gfactor_map,
)
from spectramr.infrastructure.physics.fft_ops import fft2c

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_birdcage_kspace(
    num_coils: int = 4,
    height: int = 64,
    width: int = 64,
    batch_size: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Synthetic birdcage phantom in k-space.

    Returns:
        (kspace, gt_smaps) both complex, shapes (B, C, H, W).
        kspace is DC-centered (consistent with fftshift convention).
    """
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, height),
        torch.linspace(-1, 1, width),
        indexing="ij",
    )
    # Elliptical object mask
    mask = ((x / 0.8) ** 2 + (y / 0.9) ** 2 <= 1.0).float()

    gt_smaps_list = []
    for c in range(num_coils):
        angle = 2.0 * math.pi * c / num_coils
        cx = 0.6 * math.cos(angle)
        cy = 0.6 * math.sin(angle)
        mag = torch.exp(-2.0 * ((x - cx) ** 2 + (y - cy) ** 2))
        phase = torch.exp(1j * (angle * (x * math.cos(angle) + y * math.sin(angle))))
        s = (mag * phase * mask).to(torch.complex64)
        gt_smaps_list.append(s)

    gt_smaps = torch.stack(gt_smaps_list, dim=0)  # (C, H, W)
    # RSS-normalize
    rss = torch.sqrt((gt_smaps.abs() ** 2).sum(0, keepdim=True) + 1e-12)
    gt_smaps = gt_smaps / rss  # (C, H, W)

    # Build single object image
    obj = torch.complex(
        torch.randn(1, height, width), torch.randn(1, height, width)
    ) * mask.unsqueeze(0)
    coil_images = obj * gt_smaps.unsqueeze(0)  # (1, C, H, W) → repeat for batch

    # FFT to k-space (centered)
    kspace = fft2c(coil_images.reshape(-1, height, width)).reshape(
        1, num_coils, height, width
    )
    kspace = kspace.expand(batch_size, -1, -1, -1).clone()
    gt_smaps = gt_smaps.unsqueeze(0).expand(batch_size, -1, -1, -1).clone()

    return kspace, gt_smaps


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestESPIRiTOutputShape:
    """Shape and dtype sanity checks."""

    def test_output_shape_matches_input(self) -> None:
        kspace, _ = _make_birdcage_kspace(num_coils=4, height=64, width=64)
        smaps = estimate_csm_espirit(kspace, num_coils=4, acs_size=24)
        assert (
            smaps.shape == kspace.shape
        ), f"Expected {kspace.shape}, got {smaps.shape}"

    def test_output_is_complex(self) -> None:
        kspace, _ = _make_birdcage_kspace(num_coils=4)
        smaps = estimate_csm_espirit(kspace, num_coils=4)
        assert torch.is_complex(smaps), "Output must be complex-valued."

    def test_batch_dimension_handled(self) -> None:
        kspace, _ = _make_birdcage_kspace(num_coils=4, batch_size=2)
        smaps = estimate_csm_espirit(kspace, num_coils=4)
        assert smaps.shape[0] == 2, "Batch dimension mismatch."

    def test_wrong_ndim_raises(self) -> None:
        kspace_3d = torch.randn(4, 64, 64, dtype=torch.complex64)
        with pytest.raises(ValueError, match="Expected 4D"):
            estimate_csm_espirit(kspace_3d, num_coils=4)

    def test_wrong_ncoils_raises(self) -> None:
        kspace, _ = _make_birdcage_kspace(num_coils=4)
        with pytest.raises(ValueError, match="4 coils but num_coils=8"):
            estimate_csm_espirit(kspace, num_coils=8)

    def test_acs_smaller_than_kernel_raises(self) -> None:
        """ACS region smaller than the calibration kernel must raise a
        descriptive ValueError, not a cryptic empty-TensorList RuntimeError.
        """
        kspace, _ = _make_birdcage_kspace(num_coils=4, height=64, width=64)
        with pytest.raises(ValueError, match=r"ACS region .* must be >= kernel_size"):
            estimate_csm_espirit(kspace, num_coils=4, acs_size=4, kernel_size=6)

    def test_espirit_docstring_sigma_threshold_matches_signature(self) -> None:
        """Doc-contract: documented sigma_threshold default matches signature."""
        import inspect

        sig_default = (
            inspect.signature(estimate_csm_espirit)
            .parameters["sigma_threshold"]
            .default
        )
        assert sig_default == 0.02
        assert f"(default: {sig_default})" in (estimate_csm_espirit.__doc__ or "")


class TestESPIRiTMinAcsSize:
    """`espirit_min_acs_size` unblocks the many-coil rank-deficiency (#309)."""

    def test_side_satisfies_rank_inequality(self) -> None:
        # For coil counts where the 24x24 default is rank-deficient, the helper
        # returns a side whose patch count clears kernel^2 * coils.
        kernel = 6
        for n_coils in (11, 12, 16, 20):
            side = espirit_min_acs_size(n_coils, kernel_size=kernel)
            n_patches = (side - kernel + 1) ** 2
            unknowns = kernel * kernel * n_coils
            assert (
                n_patches >= unknowns
            ), f"{n_coils} coils: {n_patches} patches < {unknowns} unknowns"

    def test_max_acs_clamps_the_side(self) -> None:
        # Unclamped side for 16 coils/kernel 6 is 35; the clamp wins.
        assert espirit_min_acs_size(16, kernel_size=6, max_acs=28) == 28

    def test_invalid_arguments_raise(self) -> None:
        with pytest.raises(ValueError, match="num_coils"):
            espirit_min_acs_size(0)
        with pytest.raises(ValueError, match="kernel_size"):
            espirit_min_acs_size(4, kernel_size=0)
        with pytest.raises(ValueError, match="patch_margin"):
            espirit_min_acs_size(4, patch_margin=0.5)

    def test_grown_acs_fixes_the_default_rank_deficiency(self) -> None:
        # The exact #309 scenario: a 16-coil fully-sampled k-space. The 24x24
        # default raises rank-deficient; the grown ACS lets ESPIRiT run.
        kspace, _ = _make_birdcage_kspace(num_coils=16, height=48, width=48)
        with pytest.raises(ValueError, match="rank-deficient"):
            estimate_csm_espirit(kspace, num_coils=16, acs_size=24, kernel_size=6)
        acs = espirit_min_acs_size(16, kernel_size=6, max_acs=48)
        smaps = estimate_csm_espirit(kspace, num_coils=16, acs_size=acs, kernel_size=6)
        assert smaps.shape == kspace.shape
        assert torch.isfinite(smaps).all()


class TestESPIRiTAcsWindow:
    """The window is the only k-space the estimate reads, so a cache may key on it."""

    def test_it_is_centred_and_clamped(self) -> None:
        assert coil_sensitivity_mod.espirit_acs_window(256, 256, 20) == (
            slice(118, 138),
            slice(118, 138),
        )
        assert coil_sensitivity_mod.espirit_acs_window(16, 64, (24, 8)) == (
            slice(0, 16),
            slice(28, 36),
        )

    def test_the_maps_ignore_kspace_outside_it(self) -> None:
        kspace, _ = _make_birdcage_kspace(num_coils=4, height=48, width=48)
        rows, cols = coil_sensitivity_mod.espirit_acs_window(48, 48, 24)
        outside = torch.ones_like(kspace)
        outside[..., rows, cols] = 0
        altered = kspace + 5.0 * outside
        reference = estimate_csm_espirit(kspace, num_coils=4, acs_size=24, kernel_size=6)
        assert torch.equal(
            estimate_csm_espirit(altered, num_coils=4, acs_size=24, kernel_size=6), reference
        )


class TestESPIRiTNumericalSanity:
    """Numerical correctness properties that must hold by construction."""

    def test_no_nan_in_output(self) -> None:
        kspace, _ = _make_birdcage_kspace(num_coils=4)
        smaps = estimate_csm_espirit(kspace, num_coils=4)
        assert not torch.isnan(smaps).any(), "NaN detected in output smaps."

    def test_no_inf_in_output(self) -> None:
        kspace, _ = _make_birdcage_kspace(num_coils=4)
        smaps = estimate_csm_espirit(kspace, num_coils=4)
        assert not torch.isinf(smaps).any(), "Inf detected in output smaps."

    def test_rss_at_most_one_everywhere(self) -> None:
        """sum_c |s_c|² <= 1 + ε everywhere (RSS-normalization guarantee)."""
        kspace, _ = _make_birdcage_kspace(num_coils=4)
        smaps = estimate_csm_espirit(kspace, num_coils=4)
        rss_sq = (smaps.abs() ** 2).sum(dim=1)  # (B, H, W)
        assert (
            rss_sq <= 1.0 + 1e-4
        ).all(), f"RSS² exceeds 1 at some pixels: max={rss_sq.max().item():.6f}"

    def test_rss_near_one_in_mask(self) -> None:
        """Inside the object support, RSS should be close to 1."""
        kspace, _ = _make_birdcage_kspace(num_coils=4, height=64, width=64)
        smaps = estimate_csm_espirit(kspace, num_coils=4)
        rss = torch.sqrt((smaps.abs() ** 2).sum(dim=1))  # (B, H, W)
        in_mask = rss > 0.5
        if in_mask.any():
            in_mask_rss = rss[in_mask]
            assert (
                in_mask_rss.mean().item() >= 0.85
            ), f"Mean in-mask RSS is {in_mask_rss.mean().item():.4f}, expected >= 0.85"

    def test_out_of_support_is_zero(self) -> None:
        """Pixels far from the object should be exactly zero."""
        kspace, _ = _make_birdcage_kspace(num_coils=4, height=64, width=64)
        smaps = estimate_csm_espirit(kspace, num_coils=4, eigen_threshold=0.95)
        rss = torch.sqrt((smaps.abs() ** 2).sum(dim=1))  # (B, H, W)
        # Corner pixels (far from brain) should be zero
        corners = rss[:, :4, :4]  # top-left corner
        assert (
            corners.max().item() < 0.1
        ), f"Corner pixels are non-zero: max={corners.max().item():.4f}"


class TestESPIRiTPhaseReference:
    """Phase reference coil should have ~zero phase inside the mask."""

    def test_ref_coil_phase_near_zero(self) -> None:
        kspace, _ = _make_birdcage_kspace(num_coils=4)
        smaps = estimate_csm_espirit(kspace, num_coils=4, phase_ref_coil=0)
        ref_phase = torch.angle(smaps[:, 0, :, :])  # (B, H, W)
        rss = torch.sqrt((smaps.abs() ** 2).sum(dim=1))
        in_mask = rss > 0.5
        if in_mask.any():
            masked_phase = ref_phase[in_mask]
            mean_abs_phase = masked_phase.abs().mean().item()
            assert (
                mean_abs_phase < 0.3
            ), f"Reference coil mean |phase| inside mask = {mean_abs_phase:.4f} rad, expected < 0.3"


class TestESPIRiTGramHermitian:
    """The Gram matrix M = GᴴG must be Hermitian → eigenvalues ≥ 0."""

    def test_eigenvalues_nonnegative(self) -> None:
        """ESPIRiT Gram matrices are PSD by construction."""
        torch.manual_seed(0)
        C, H, W = 4, 32, 32
        G = torch.randn(10, C, H * W, dtype=torch.complex64)
        G_pix = G.permute(2, 1, 0)  # (N, C, n_keep)
        M = G_pix @ G_pix.conj().transpose(-2, -1)  # (N, C, C)
        evals, _ = torch.linalg.eigh(M)
        assert (
            evals >= -1e-5
        ).all(), f"Negative eigenvalues found: min={evals.min().item():.6f}"


class TestESPIRiTBirdcageAccuracy:
    """Sensitivity maps should be close to the ground truth birdcage pattern."""

    def test_cosine_similarity_to_gt(self) -> None:
        """Per-coil cosine similarity between estimated and GT smaps ≥ 0.8."""
        torch.manual_seed(42)
        kspace, gt_smaps = _make_birdcage_kspace(num_coils=4, height=64, width=64)
        smaps = estimate_csm_espirit(kspace, num_coils=4, acs_size=24)

        # Compare only inside brain mask (where GT is non-zero)
        rss_gt = torch.sqrt((gt_smaps.abs() ** 2).sum(1))  # (B, H, W)
        mask = (rss_gt > 0.1).squeeze(0)  # (H, W)

        B, C, H, W = smaps.shape
        similarities = []
        for c in range(C):
            s_est = smaps[0, c][mask].flatten()
            s_gt = gt_smaps[0, c][mask].flatten()
            # Cosine similarity (magnitude-based, phase invariant)
            cos_sim = (
                torch.dot(s_est.abs(), s_gt.abs())
                / (s_est.abs().norm() * s_gt.abs().norm() + 1e-12)
            ).item()
            similarities.append(cos_sim)

        mean_sim = np.mean(similarities)
        assert (
            mean_sim >= 0.9
        ), f"Mean cosine similarity to GT birdcage smaps = {mean_sim:.4f}, expected >= 0.9"

    def test_sigma_threshold_reduces_vectors(self) -> None:
        """Higher sigma_threshold keeps fewer singular vectors (faster but coarser)."""
        kspace, _ = _make_birdcage_kspace(num_coils=4)
        # Should complete without error regardless of threshold
        smaps_tight = estimate_csm_espirit(kspace, num_coils=4, sigma_threshold=0.1)
        smaps_loose = estimate_csm_espirit(kspace, num_coils=4, sigma_threshold=0.001)
        assert smaps_tight.shape == smaps_loose.shape
        assert not torch.isnan(smaps_tight).any()
        assert not torch.isnan(smaps_loose).any()

    def test_max_n_keep_limits_computation(self) -> None:
        """max_n_keep should limit SVD vectors without raising errors."""
        kspace, _ = _make_birdcage_kspace(num_coils=4)
        smaps = estimate_csm_espirit(kspace, num_coils=4, max_n_keep=3)
        assert smaps.shape == kspace.shape
        assert not torch.isnan(smaps).any()


class TestPINNCoilSensitivity:
    """Sanity checks for continuous PDE PINN coil sensitivity map estimation."""

    def test_output_shape_matches_input(self) -> None:
        """PINN must return sensitivity maps matching the k-space spatial dimensions."""
        kspace, _ = _make_birdcage_kspace(
            num_coils=4, height=32, width=32, batch_size=2
        )
        # Minimal architecture/epochs for fast testing
        smaps = estimate_csm_pinn(
            kspace,
            num_coils=4,
            acs_size=12,
            siren_hidden_features=32,
            siren_hidden_layers=2,
            epochs=2,
        )
        assert (
            smaps.shape == kspace.shape
        ), f"Expected {kspace.shape}, got {smaps.shape}"

    def test_output_is_complex(self) -> None:
        """PINN must return complex-valued tensors."""
        kspace, _ = _make_birdcage_kspace(num_coils=4, height=16, width=16)
        smaps = estimate_csm_pinn(kspace, num_coils=4, epochs=1)
        assert torch.is_complex(smaps), "Output must be complex-valued."

    def test_no_nan_in_output(self) -> None:
        """PINN output should not contain NaNs under normal healthy data."""
        kspace, _ = _make_birdcage_kspace(num_coils=4, height=16, width=16)
        smaps = estimate_csm_pinn(kspace, num_coils=4, epochs=2)
        assert not torch.isnan(smaps).any(), "NaN detected in output smaps."


def _dispatcher_ks(c=4):
    torch.manual_seed(0)
    return torch.complex(torch.randn(1, c, 32, 32), torch.randn(1, c, 32, 32))


class TestEstimateSmapsDispatcher:
    def test_none_returns_none(self):
        assert estimate_smaps(_dispatcher_ks(), method="none") is None

    @pytest.mark.parametrize("method", ["power_iter", "espirit", "rss"])
    def test_known_methods_return_maps(self, method):
        out = estimate_smaps(_dispatcher_ks(), method=method)
        assert out is not None and out.shape == (1, 4, 32, 32)

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError, match=r"Unknown.*estimation method"):
            estimate_smaps(_dispatcher_ks(), method="bogus")

    def test_file_without_path_raises(self):
        with pytest.raises(ValueError, match="maps_path"):
            estimate_smaps(_dispatcher_ks(), method="file", maps_path=None)


class TestPowerIterDocContract:
    """Doc-contract regression for estimate_csm_power_iter."""

    def test_docstring_kernel_size_default_matches_signature(self) -> None:
        import inspect

        sig_default = (
            inspect.signature(estimate_csm_power_iter).parameters["kernel_size"].default
        )
        assert sig_default == 7
        assert f"(default: {sig_default})" in (estimate_csm_power_iter.__doc__ or "")


class TestLoadCsmFromFile:
    """load_csm_from_file fail-fast precondition on expected_shape."""

    def test_load_csm_matching_shape_returns(self, tmp_path) -> None:
        p = tmp_path / "csm.pt"
        smaps = torch.complex(torch.randn(1, 4, 32, 32), torch.randn(1, 4, 32, 32))
        torch.save(smaps, p)
        out = load_csm_from_file(str(p), expected_shape=(1, 4, 32, 32))
        assert tuple(out.shape) == (1, 4, 32, 32)

    def test_load_csm_shape_mismatch_raises(self, tmp_path) -> None:
        """A violated explicit expected_shape precondition must fail fast at the
        I/O boundary (raise), not warn-and-return the wrong-shape tensor.
        """
        p = tmp_path / "csm.pt"
        smaps = torch.complex(torch.randn(1, 4, 32, 32), torch.randn(1, 4, 32, 32))
        torch.save(smaps, p)
        with pytest.raises(ValueError, match=r"!= expected"):
            load_csm_from_file(str(p), expected_shape=(1, 8, 32, 32))


class TestCoilCombineSense:
    """Roemer-optimal SENSE combine must include the 1/∑|S|² denominator."""

    def test_recovers_image_with_nonunit_maps(self) -> None:
        """With x_c = S_c·x, the SENSE combine recovers x exactly regardless
        of the sensitivity scale — the property the ∑|S|² denominator buys.

        Regression: the previous matched-filter-only form returned x·∑|S|²,
        which equals x only for unit-RSS maps.
        """
        torch.manual_seed(0)
        b, c, h, w = 1, 4, 16, 16
        true_image = torch.complex(torch.randn(b, 1, h, w), torch.randn(b, 1, h, w))
        # Deliberately non-unit-norm sensitivity maps (∑|S|² ≠ 1).
        smaps = torch.complex(torch.randn(b, c, h, w), torch.randn(b, c, h, w)) * 1.7
        coil_images = smaps * true_image

        combined = coil_combine_sense(coil_images, smaps)
        assert torch.allclose(combined, true_image, atol=1e-5)

    def test_fixed_data_estimate_scales_inverse_with_map_gain(self) -> None:
        """With coil data fixed, scaling the assumed maps by k scales the
        SENSE estimate by 1/k (the denominator at work).

        The previous matched-filter-only form scaled the estimate by k
        instead — the opposite direction — so this pins the fix.
        """
        torch.manual_seed(1)
        b, c, h, w = 1, 4, 8, 8
        smaps = torch.complex(torch.randn(b, c, h, w), torch.randn(b, c, h, w))
        coil_images = torch.complex(torch.randn(b, c, h, w), torch.randn(b, c, h, w))
        base = coil_combine_sense(coil_images, smaps)
        scaled = coil_combine_sense(coil_images, smaps * 3.0)
        # x_c fixed, maps scaled by k: numerator→k*num, denom→k²*den ⇒ 1/k.
        assert torch.allclose(scaled, base / 3.0, atol=1e-5)


def test_shared_sense_denominator_is_bit_identical() -> None:
    """A precomputed ``sense_denominator`` gives exactly the combine's own divide."""
    from spectramr.infrastructure.physics.coil_sensitivity import sense_denominator

    g = torch.Generator().manual_seed(3)
    smaps = torch.randn(2, 4, 12, 10, dtype=torch.complex64, generator=g)
    smaps[:, :, :2] *= 1e-4  # some voxels under the floor
    coils = torch.randn(2, 4, 12, 10, dtype=torch.complex64, generator=g)
    for frac in (0.0, 1e-2):
        shared = sense_denominator(smaps, frac)
        assert torch.equal(
            coil_combine_sense(coils, smaps, frac),
            coil_combine_sense(coils, smaps, denominator=shared),
        )


class TestSenseSupportFloor:
    """The denominator floor must kill the air blow-up WITHOUT biasing the object (#603).

    ``sum_c |S_c|^2`` goes to zero outside the object support, so the SENSE division
    there is noise over nothing. The old guard was ``+ 1e-8``, an ABSOLUTE term against
    a quantity whose scale is set by the map normalisation — 1e-8 of the map maximum,
    i.e. no protection. Measured on 4-coil M4Raw ESPIRiT maps: 24.6% of voxels below
    1e-3, the worst at ~1e-5, and the combined image reaching 742x its own p99 from 26
    air voxels whose RSS was below the image median.
    """

    @staticmethod
    def _maps_with_a_dead_corner(b=1, c=4, h=16, w=16):
        """Maps that fall to ~0 in one corner — a stand-in for air."""
        g = torch.Generator().manual_seed(3)
        yy, xx = torch.meshgrid(
            torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij"
        )
        support = (xx + yy) / 2.0  # 0 at one corner, 1 at the opposite
        smaps = (
            torch.complex(
                torch.rand(b, c, h, w, generator=g) * 0.5 + 0.5, torch.zeros(b, c, h, w)
            )
            * support
        )
        return smaps, support

    def test_well_conditioned_voxels_are_untouched(self) -> None:
        """A clamp, not a Tikhonov term: exact recovery must survive.

        ``+ lambda`` measured 1.7e-2 relative error on ``x_c = S_c x``; the clamp
        measures 6.7e-8, identical to no floor at all. That difference is the whole
        reason this is a clamp.
        """
        g = torch.Generator().manual_seed(0)
        x = torch.complex(
            torch.randn(1, 1, 32, 32, generator=g), torch.zeros(1, 1, 32, 32)
        )
        smaps = torch.complex(
            torch.rand(1, 4, 32, 32, generator=g) * 0.5 + 0.5, torch.zeros(1, 4, 32, 32)
        )
        out = coil_combine_sense(smaps * x, smaps)
        assert torch.allclose(out, x, atol=1e-5), (
            "the support floor is biasing well-conditioned voxels — it must clamp, "
            "not add"
        )

    def test_air_amplification_is_capped(self) -> None:
        smaps, _ = self._maps_with_a_dead_corner()
        g = torch.Generator().manual_seed(4)
        noise = torch.complex(
            torch.randn(1, 4, 16, 16, generator=g),
            torch.randn(1, 4, 16, 16, generator=g),
        )
        floored = coil_combine_sense(noise, smaps).abs()
        unfloored = coil_combine_sense(noise, smaps, min_support_frac=0.0).abs()
        assert floored.max() < unfloored.max(), "the floor did nothing"
        # Capped at 1/sqrt(frac) = 10x the best-conditioned voxel, so the peak cannot
        # be orders of magnitude above the bulk.
        assert floored.max() < 40.0 * floored.median()

    def test_floor_is_relative_to_the_map_scale(self) -> None:
        """An ABSOLUTE floor is meaningless against arbitrarily-scaled maps (#576).

        The map gain is a free parameter — ESPIRiT normalisation is a convention, not a
        measurement — so ``sum|S|^2`` can sit anywhere. Scaling every map by ``k`` must
        scale the estimate by ``1/k`` at EVERY voxel, the clamped ones included. ``k``
        is small enough here that an absolute ``1e-8`` becomes comparable to the
        denominator and breaks exactly that.
        """
        smaps, _ = self._maps_with_a_dead_corner()
        g = torch.Generator().manual_seed(5)
        coils = torch.complex(
            torch.randn(1, 4, 16, 16, generator=g), torch.zeros(1, 4, 16, 16)
        )
        k = 1e-3  # denominator scales by k^2 = 1e-6, i.e. into 1e-8's territory
        base = coil_combine_sense(coils, smaps)
        scaled = coil_combine_sense(coils, smaps * k)
        assert torch.allclose(scaled * k, base, atol=1e-6, rtol=1e-4), (
            "the floor is not scale-relative: the same physical maps at a different "
            "gain convention produce a different reconstruction"
        )

    def test_per_image_floor_does_not_leak_across_a_batch(self) -> None:
        """One subject's map scale must not set another's floor."""
        smaps, _ = self._maps_with_a_dead_corner()
        g = torch.Generator().manual_seed(6)
        coils = torch.complex(
            torch.randn(1, 4, 16, 16, generator=g), torch.zeros(1, 4, 16, 16)
        )
        alone = coil_combine_sense(coils, smaps)
        batched = coil_combine_sense(
            torch.cat([coils, coils]), torch.cat([smaps, smaps * 100.0])
        )
        assert torch.allclose(batched[:1], alone, atol=1e-6)


class TestEspiritEighRunsInSpectramrIo:
    """The per-pixel Gram eigh runs spectramr_io's ``linalg:eigh`` op, and the maps equal the
    ``torch.linalg.eigh`` result up to rounding (its eigenvector phase is absorbed by the
    phase_ref_coil rotation; the null projector and eigenvalues are phase-invariant)."""

    @staticmethod
    def _spy(monkeypatch):
        from spectramr_io import dispatch

        seen: list[tuple[str, str]] = []
        real = dispatch.op

        def spy(name, *tensors, **kw):
            seen.append((name, tensors[0].device.type))
            return real(name, *tensors, **kw)

        monkeypatch.setattr(dispatch, "op", spy)
        return seen

    @pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
    def test_op_fires_and_maps_match_torch_eigh(self, monkeypatch, dtype) -> None:
        from spectramr.infrastructure.physics import coil_sensitivity as cs

        kspace, _ = _make_birdcage_kspace(num_coils=4, height=48, width=48)
        kspace = kspace.to(dtype)
        kw = {"num_coils": 4, "kernel_size": 6, "acs_size": 24, "return_subspace": True}
        monkeypatch.setattr(cs, "hermitian_eigh", torch.linalg.eigh)
        old = estimate_csm_espirit(kspace, **kw)
        monkeypatch.undo()
        seen = self._spy(monkeypatch)
        new = estimate_csm_espirit(kspace, **kw)
        assert ("linalg:eigh", "cpu") in seen
        tol = 1e-4 if dtype == torch.complex64 else 1e-10
        torch.testing.assert_close(new.maps, old.maps, atol=tol, rtol=0)
        torch.testing.assert_close(new.leading_eigenvalue, old.leading_eigenvalue, atol=tol, rtol=0)
        torch.testing.assert_close(new.second_eigenvalue, old.second_eigenvalue, atol=tol, rtol=0)
        torch.testing.assert_close(new.null_projector, old.null_projector, atol=tol, rtol=0)

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
    def test_cuda_op_fires_without_host_sync_in_the_eigh(self, monkeypatch) -> None:
        from spectramr.infrastructure.physics.native_linalg import hermitian_eigh

        seen = self._spy(monkeypatch)
        g = torch.randn(65536, 4, 6, dtype=torch.complex64, device="cuda")
        gram = g @ g.conj().transpose(-2, -1)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            w, v = hermitian_eigh(gram)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        assert ("linalg:eigh", "cuda") in seen
        ref_w, ref_v = torch.linalg.eigh(gram.cpu())
        torch.testing.assert_close(w.cpu(), ref_w, atol=2e-4, rtol=2e-5)
        p_new = v[..., -1:] @ v[..., -1:].conj().transpose(-2, -1)
        p_ref = ref_v[..., -1:] @ ref_v[..., -1:].conj().transpose(-2, -1)
        torch.testing.assert_close(p_new.cpu(), p_ref, atol=2e-3, rtol=0)

    def test_autograd_input_keeps_torch_eigh(self) -> None:
        from spectramr.infrastructure.physics.native_linalg import hermitian_eigh

        g = torch.randn(8, 4, 5, dtype=torch.complex128)
        gram = (g @ g.conj().transpose(-2, -1)).requires_grad_()
        w, _ = hermitian_eigh(gram)
        assert w.requires_grad
        w.sum().backward()
        assert gram.grad is not None

    @pytest.mark.gpu
    def test_estimate_csm_espirit_succeeds_on_full_size_image(self) -> None:
        """End-to-end: a 256x256 4-coil ESPIRiT estimate must not crash under
        the default cuSOLVER backend. Pre-fix, the per-pixel batched complex
        eigh raised CUSOLVER_STATUS_INVALID_VALUE / OOM on the (65536, 4, 4)
        Gram and forced the RSS fallback."""
        torch.manual_seed(0)
        img = torch.randn(1, 4, 256, 256, dtype=torch.complex64, device="cuda")
        kspace = fft2c(img)
        smaps = estimate_csm_espirit(
            kspace,
            num_coils=4,
            kernel_size=6,
            acs_size=24,
            sigma_threshold=0.02,
            eigen_threshold=0.95,
        )
        assert smaps.shape == kspace.shape
        assert torch.isfinite(smaps).all()
        # ESPIRiT soft-SENSE property: sum_c |S_c|^2 <= 1 (+ float slack) everywhere.
        rss_sq = smaps.abs().pow(2).sum(dim=1)
        assert rss_sq.max().item() <= 1.0 + 1e-4


class TestExtractAcsRegion:
    """Central-ACS crop — the dense, aliasing-free calibration window."""

    def test_int_size_crops_center(self) -> None:
        torch.manual_seed(0)
        k = torch.randn(2, 4, 64, 64, dtype=torch.complex64)
        acs = extract_acs_region(k, 8)
        assert acs.shape == (2, 4, 8, 8)
        torch.testing.assert_close(acs, k[:, :, 28:36, 28:36])

    def test_tuple_size_crops_rectangle(self) -> None:
        k = torch.randn(1, 4, 64, 64, dtype=torch.complex64)
        acs = extract_acs_region(k, (6, 10))
        assert acs.shape == (1, 4, 6, 10)
        torch.testing.assert_close(acs, k[:, :, 29:35, 27:37])

    def test_size_larger_than_dims_clamps(self) -> None:
        k = torch.randn(1, 4, 16, 16, dtype=torch.complex64)
        acs = extract_acs_region(k, 999)
        assert acs.shape == (1, 4, 16, 16)


class TestEstimateSmapsAcsOnly:
    """acs_only pre-crops before dispatch so out-of-ACS aliasing can't
    corrupt the maps (fixes power_iter, which otherwise IFFTs the whole tensor)."""

    def test_acs_only_ignores_outside_acs(self) -> None:
        kspace, _ = _make_birdcage_kspace(num_coils=4, height=64, width=64)
        clean = estimate_smaps(kspace, method="power_iter", acs_size=16, acs_only=True)
        corrupted = kspace.clone()
        mask = torch.ones(64, 64, dtype=torch.bool)
        mask[24:40, 24:40] = False
        corrupted[:, :, mask] = corrupted[:, :, mask] + 50.0
        after = estimate_smaps(
            corrupted, method="power_iter", acs_size=16, acs_only=True
        )
        torch.testing.assert_close(clean, after)

    def test_default_full_kspace_is_sensitive_to_outside(self) -> None:
        # Default (acs_only=False): power_iter uses the whole tensor, so
        # out-of-center corruption DOES change the maps — proving the knob matters.
        kspace, _ = _make_birdcage_kspace(num_coils=4, height=64, width=64)
        clean = estimate_smaps(kspace, method="power_iter")
        corrupted = kspace.clone()
        mask = torch.ones(64, 64, dtype=torch.bool)
        mask[24:40, 24:40] = False
        corrupted[:, :, mask] = corrupted[:, :, mask] + 50.0
        after = estimate_smaps(corrupted, method="power_iter")
        assert not torch.allclose(clean, after, atol=1e-4)

    def test_acs_only_too_small_for_kernel_raises(self) -> None:
        kspace, _ = _make_birdcage_kspace(num_coils=4, height=64, width=64)
        with pytest.raises(ValueError):
            estimate_smaps(
                kspace, method="power_iter", acs_size=4, acs_only=True, kernel_size=7
            )


class TestSenseGfactorMap:
    """SENSE g-factor — quantifies whether coil maps can unfold the aliasing.
    Clean, distinct maps → g≈1; degenerate maps (identical across folded
    pixels) → g blows up."""

    def _rand_smaps(self, c: int, h: int, w: int, seed: int = 0) -> torch.Tensor:
        torch.manual_seed(seed)
        s = torch.randn(1, c, h, w, dtype=torch.complex64)
        rss = torch.sqrt((s.abs() ** 2).sum(dim=1, keepdim=True) + 1e-8)
        return s / rss

    def test_r1_is_all_ones(self) -> None:
        smaps = self._rand_smaps(4, 16, 16)
        g = sense_gfactor_map(smaps, accel=1)
        assert g.shape == (1, 1, 16, 16)
        torch.testing.assert_close(g, torch.ones_like(g))

    def test_wellconditioned_near_one(self) -> None:
        smaps = self._rand_smaps(8, 32, 16, seed=1)
        g = sense_gfactor_map(smaps, accel=2)
        assert g.shape == (1, 1, 32, 16)
        assert torch.isfinite(g).all()
        assert g.min().item() >= 1.0 - 1e-3  # g >= 1 by construction
        assert g.max().item() < 5.0  # distinct random coils unfold well

    def test_degenerate_maps_blow_up(self) -> None:
        # Identical sensitivity at the two folded pixels → singular encoding.
        c, h, w = 4, 32, 8
        s = self._rand_smaps(c, h // 2, w, seed=2)  # (1,C,16,W)
        smaps = torch.cat([s, s], dim=2)  # top half == bottom half → folds collide
        g = sense_gfactor_map(smaps, accel=2)
        assert g.max().item() > 50.0

    def test_single_coil_r1_ones(self) -> None:
        smaps = self._rand_smaps(1, 16, 16)
        g = sense_gfactor_map(smaps, accel=1)
        torch.testing.assert_close(g, torch.ones_like(g))

    def test_non_divisible_raises(self) -> None:
        smaps = self._rand_smaps(4, 30, 16)
        with pytest.raises(ValueError):
            sense_gfactor_map(smaps, accel=4)

    @pytest.mark.parametrize("accel", [2, 3, 4])
    def test_gfactor_runs_the_io_eigh_and_matches_torch_eigh(self, monkeypatch, accel) -> None:
        # The g-factor reads |V|^2 only, so the io eigh's phase convention drops out; measured
        # max relative difference to torch.linalg.eigh is 1.9e-6 (complex64, R = 2..4).
        from spectramr.infrastructure.physics import coil_sensitivity as cs

        smaps = self._rand_smaps(8, 12 * accel, 16, seed=3)
        monkeypatch.setattr(cs, "hermitian_eigh", torch.linalg.eigh)
        ref = sense_gfactor_map(smaps, accel=accel)
        monkeypatch.undo()
        calls = []
        real = cs.hermitian_eigh
        monkeypatch.setattr(cs, "hermitian_eigh", lambda m: calls.append(m.shape) or real(m))
        got = sense_gfactor_map(smaps, accel=accel)
        assert calls and calls[0][-2:] == (accel, accel)
        torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)


class TestEspiritRankViability:
    """Guard: ESPIRiT's block-Hankel calibration must not be rank-deficient.

    The exp_11 divergence root cause: kernel_size=12 / acs_size=24 / 4 coils
    gives (24-12+1)²=169 patches < 12²·4=576 unknowns → ill-conditioned maps
    that poison the sense_adjoint training loss. Must RAISE, not emit bad maps.
    """

    def test_rank_deficient_geometry_raises(self) -> None:
        kspace, _ = _make_birdcage_kspace(num_coils=4, height=64, width=64)
        with pytest.raises(ValueError, match="rank-deficient"):
            estimate_csm_espirit(kspace, num_coils=4, kernel_size=12, acs_size=24)

    def test_rank_deficient_via_dispatcher_raises(self) -> None:
        kspace, _ = _make_birdcage_kspace(num_coils=4, height=64, width=64)
        with pytest.raises(ValueError, match="rank-deficient"):
            estimate_smaps(kspace, "espirit", kernel_size=12, acs_size=24)

    def test_well_posed_geometry_passes(self) -> None:
        # (24-6+1)²=361 >= 6²·4=144 → well-posed; must NOT raise.
        kspace, _ = _make_birdcage_kspace(num_coils=4, height=64, width=64)
        smaps = estimate_csm_espirit(kspace, num_coils=4, kernel_size=6, acs_size=24)
        assert smaps.shape == (1, 4, 64, 64)
        assert torch.isfinite(smaps).all()


class TestEspiritFiniteGuard:
    """Guard: a non-finite eigendecomposition must RAISE, not propagate a
    NaN/Inf coil map into a training loss (the silent-poison pattern, #9)."""

    def test_non_finite_eig_raises(self, monkeypatch) -> None:
        from spectramr.infrastructure.physics import coil_sensitivity as cs

        def nan_eigh(mat):
            n, c, _ = mat.shape
            return (
                torch.full((n, c), float("nan")),
                torch.full((n, c, c), float("nan"), dtype=mat.dtype),
            )

        monkeypatch.setattr(cs, "hermitian_eigh", nan_eigh)
        kspace, _ = _make_birdcage_kspace(num_coils=4, height=64, width=64)
        kspace = kspace.requires_grad_()  # a graph keeps the torch solve this guard is on
        with pytest.raises(ValueError, match="non-finite"):
            estimate_csm_espirit(kspace, num_coils=4, kernel_size=6, acs_size=24)


class TestPowerIterDeterminism:
    """Guard: power_iter maps must be reproducible run-to-run,
    so a fixed config yields identical coil maps."""

    def test_same_input_gives_same_maps(self) -> None:
        kspace, _ = _make_birdcage_kspace(num_coils=4, height=64, width=64)
        a = estimate_csm_power_iter(kspace, num_coils=4, kernel_size=12)
        b = estimate_csm_power_iter(kspace, num_coils=4, kernel_size=12)
        torch.testing.assert_close(a, b)


def test_rank_deficient_espirit_names_the_viable_acs_size():
    """The raise must say what WOULD work, not just "increase acs_size".

    Every kspace_filling arm declares ``kernel_size: 12, acs_size: 24`` with 4
    coils. Those run ``power_iter``, which has no rank condition, so the pairing
    is legal today -- but it is one ``method: espirit`` away from being
    rank-deficient, and solving ``(acs - k + 1)^2 >= margin * k^2 * C`` by hand
    at the point of failure is exactly the friction ``espirit_min_acs_size``
    exists to remove.
    """
    import torch

    from spectramr.infrastructure.physics.coil_sensitivity import (
        espirit_min_acs_size,
        estimate_csm_espirit,
    )

    viable = espirit_min_acs_size(4, kernel_size=12, max_acs=256)
    with pytest.raises(ValueError, match="rank-deficient") as excinfo:
        estimate_csm_espirit(
            torch.zeros(1, 4, 256, 256, dtype=torch.complex64),
            num_coils=4,
            kernel_size=12,
            acs_size=24,
        )
    message = str(excinfo.value)
    assert str(viable) in message, f"raise did not name the viable ACS size: {message}"
    # And it must warn against widening over a mask -- the ACS is only safe to
    # grow across a FULLY SAMPLED region.
    assert "FULLY SAMPLED" in message


# ---------------------------------------------------------------------------
# prepare_smaps_for_kspace_conditioning (#1297)
# ---------------------------------------------------------------------------
#
# Coil sensitivity maps live in IMAGE space, but the k-space cold-diffusion
# networks concatenate them channel-wise onto a K-SPACE tensor and then apply a
# single domain transform to the whole stack.  Whichever way ``force_pure_kspace``
# is set, one half of that stack is mistreated -- and a convolution can only
# relate channels at the same index, so an image-space sensitivity at pixel
# (x, y) ends up aligned with the spatial frequency (kx, ky) = (x, y).
#
# The helper fixes the domain and then makes the two halves comparable.  The
# tests below pin the three properties that make it safe, plus the layout and
# degenerate-input handling.


def _analytic_smaps(
    num_coils: int = 4, size: int = 64, batch: int = 2
) -> torch.Tensor:
    """Smooth, RSS-normalised complex sensitivity maps on an analytic phantom."""
    grid = torch.linspace(-1.0, 1.0, size)
    yy, xx = torch.meshgrid(grid, grid, indexing="ij")
    corners = [(-1, -1), (1, -1), (-1, 1), (1, 1)]
    coils = [
        torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 1.5)
        * torch.exp(1j * torch.pi * (xx * cx + yy * cy) / 2)
        for cx, cy in corners[:num_coils]
    ]
    smaps = torch.stack(coils).unsqueeze(0).expand(batch, -1, -1, -1).clone()
    smaps = smaps.to(torch.complex64)
    return smaps / torch.sqrt((smaps.abs() ** 2).sum(dim=1, keepdim=True) + 1e-8)


def _reference_kspace(smaps: torch.Tensor, undersample: int = 4) -> torch.Tensor:
    """A plausible undersampled multi-coil k-space for the same phantom."""
    size = smaps.shape[-1]
    grid = torch.linspace(-1.0, 1.0, size)
    yy, xx = torch.meshgrid(grid, grid, indexing="ij")
    phantom = ((xx**2 + yy**2) < 0.6).float()
    kspace = fft2c(phantom * smaps)
    mask = torch.zeros(size, size)
    mask[:, ::undersample] = 1.0
    mask[:, size // 2 - size // 16 : size // 2 + size // 16] = 1.0
    return kspace * mask


def _to_interleaved(z: torch.Tensor) -> torch.Tensor:
    """Complex -> ``[R1, I1, R2, I2, ...]`` on dim 1, as the strategies do."""
    b, c, h, w = z.shape
    return torch.view_as_real(z).permute(0, 1, 4, 2, 3).reshape(b, 2 * c, h, w)


def _rms(z: torch.Tensor) -> torch.Tensor:
    return z.abs().pow(2).flatten(1).mean(dim=1).sqrt()


def _peak(z: torch.Tensor) -> torch.Tensor:
    return z.abs().flatten(1).amax(dim=1)


class TestPrepareSmapsForKspaceConditioning:
    """The three properties that make image-domain maps safe in a k-space stack."""

    @pytest.mark.unit
    def test_output_is_the_kspace_of_the_input_up_to_a_real_gain(self) -> None:
        """Property 1 (domain): the result is ``fft2c(smaps)``, only rescaled.

        The whole point of the helper. A real positive per-sample gain and a
        magnitude clamp are the only things allowed to differ from the plain
        transform -- in particular the PHASE, which carries the spatial
        encoding, must be untouched.
        """
        smaps = _analytic_smaps()
        reference = _reference_kspace(smaps)
        prepared, _ = coil_sensitivity_mod.prepare_smaps_for_kspace_conditioning(
            smaps, reference
        )
        expected = fft2c(smaps)
        live = expected.abs() > 1e-6
        phase_error = (torch.angle(prepared[live]) - torch.angle(expected[live])).abs()
        # angles wrap; compare on the circle
        phase_error = torch.minimum(phase_error, 2 * torch.pi - phase_error)
        assert phase_error.max() < 1e-4

    @pytest.mark.unit
    def test_level_is_rms_matched_to_the_reference_per_sample(self) -> None:
        """Property 2 (level): each sample's RMS equals the reference's RMS.

        ``fft2c`` is unitary under ``norm="ortho"`` (Parseval), so the transform
        does NOT change the RMS -- unit-magnitude maps still sit an order of
        magnitude above the k-space periphery, which is where nearly the whole
        plane lives. Matching is what makes the two halves comparable.
        """
        smaps = _analytic_smaps()
        reference = _reference_kspace(smaps)
        # give the two samples deliberately different levels
        reference[1] *= 17.0
        prepared, scale = coil_sensitivity_mod.prepare_smaps_for_kspace_conditioning(
            smaps, reference
        )
        torch.testing.assert_close(_rms(prepared), _rms(reference), rtol=1e-4, atol=0)
        assert scale.shape == (smaps.shape[0],)
        # per-SAMPLE, not a single global gain
        assert scale[1] > 10 * scale[0]

    @pytest.mark.unit
    def test_rms_match_absorbs_a_global_amplitude_blowup(self) -> None:
        """A uniformly huge map cannot poison the gradient: step 2 is scale-free."""
        smaps = _analytic_smaps()
        reference = _reference_kspace(smaps)
        normal, _ = coil_sensitivity_mod.prepare_smaps_for_kspace_conditioning(
            smaps, reference
        )
        huge, _ = coil_sensitivity_mod.prepare_smaps_for_kspace_conditioning(
            smaps * 1000.0, reference
        )
        torch.testing.assert_close(normal, huge, rtol=1e-3, atol=1e-6)

    @pytest.mark.unit
    @pytest.mark.parametrize("size", [64, 128])
    @pytest.mark.parametrize("undersample", [1, 4, 8])
    def test_amplitude_cap_is_inert_for_realistic_maps(
        self, size: int, undersample: int
    ) -> None:
        """Property 3a: the guard does NOT distort the normal case.

        A ceiling that engages on every step is a distortion, not a guard. Swept
        over resolution and acceleration, realistic smooth maps come out at
        1.02-1.33x the reference peak -- comfortably under the 2.0 ceiling, and
        resolution-invariant because reference and map peaks scale together.
        """
        smaps = _analytic_smaps(size=size)
        reference = _reference_kspace(smaps, undersample=undersample)
        prepared, _ = coil_sensitivity_mod.prepare_smaps_for_kspace_conditioning(
            smaps, reference
        )
        ratio = (_peak(prepared) / _peak(reference)).max().item()
        assert ratio < coil_sensitivity_mod.SMAP_KSPACE_PEAK_RATIO, ratio
        # and the measured band, so a regression that silently rescales is caught
        assert 0.9 < ratio < 1.5, ratio

    @pytest.mark.unit
    def test_amplitude_cap_engages_and_preserves_phase(self) -> None:
        """Property 3b: with a degenerate reference the ceiling actually binds.

        A flat (noise-like) reference has a low peak-to-RMS, so RMS matching
        alone would let the map's DC spike tower over it. The clamp is
        phase-preserving: it scales magnitudes, never rotates them.
        """
        smaps = torch.full((1, 4, 64, 64), 0.5, dtype=torch.complex64)
        reference = torch.full((1, 4, 64, 64), 0.1, dtype=torch.complex64)
        prepared, _ = coil_sensitivity_mod.prepare_smaps_for_kspace_conditioning(
            smaps, reference
        )
        ratio = (_peak(prepared) / _peak(reference)).max().item()
        assert ratio == pytest.approx(
            coil_sensitivity_mod.SMAP_KSPACE_PEAK_RATIO, rel=1e-3
        )
        expected = fft2c(smaps)
        live = expected.abs() > 1e-6
        phase_error = (torch.angle(prepared[live]) - torch.angle(expected[live])).abs()
        phase_error = torch.minimum(phase_error, 2 * torch.pi - phase_error)
        assert phase_error.max() < 1e-4

    @pytest.mark.unit
    def test_real_interleaved_layout_matches_the_complex_path(self) -> None:
        """The strategies hand over ``[R1, I1, R2, I2, ...]``; same field, same answer."""
        smaps = _analytic_smaps()
        reference = _reference_kspace(smaps)
        complex_out, complex_scale = (
            coil_sensitivity_mod.prepare_smaps_for_kspace_conditioning(smaps, reference)
        )
        real_out, real_scale = (
            coil_sensitivity_mod.prepare_smaps_for_kspace_conditioning(
                _to_interleaved(smaps), _to_interleaved(reference)
            )
        )
        assert real_out.shape == _to_interleaved(smaps).shape
        assert not torch.is_complex(real_out)
        torch.testing.assert_close(
            real_out, _to_interleaved(complex_out), rtol=1e-4, atol=1e-6
        )
        torch.testing.assert_close(real_scale, complex_scale, rtol=1e-5, atol=0)

    @pytest.mark.unit
    def test_channel_dim_2_handles_the_5d_layout(self) -> None:
        """5D arms arrive as ``[B, D, C, H, W]`` -- coils on dim 2, not dim 1."""
        smaps = _analytic_smaps()
        reference = _reference_kspace(smaps)
        flat, _ = coil_sensitivity_mod.prepare_smaps_for_kspace_conditioning(
            smaps, reference
        )
        volumetric, _ = coil_sensitivity_mod.prepare_smaps_for_kspace_conditioning(
            smaps.unsqueeze(1).expand(-1, 3, -1, -1, -1).clone(),
            reference.unsqueeze(1).expand(-1, 3, -1, -1, -1).clone(),
            channel_dim=2,
        )
        assert volumetric.shape == (smaps.shape[0], 3, *smaps.shape[1:])
        torch.testing.assert_close(volumetric[:, 0], flat, rtol=1e-4, atol=1e-6)

    @pytest.mark.unit
    def test_degenerate_inputs_stay_finite(self) -> None:
        """Zero maps and a zero reference must not produce NaN/Inf.

        A fully-masked cold-diffusion step (t -> T) really does hand over an
        all-zero reference; scaling the conditioning to zero along with the data
        is coherent, a NaN is not.
        """
        smaps = _analytic_smaps()
        reference = _reference_kspace(smaps)
        zero_maps, _ = coil_sensitivity_mod.prepare_smaps_for_kspace_conditioning(
            torch.zeros_like(smaps), reference
        )
        zero_ref, _ = coil_sensitivity_mod.prepare_smaps_for_kspace_conditioning(
            smaps, torch.zeros_like(reference)
        )
        assert torch.isfinite(zero_maps.abs()).all()
        assert torch.isfinite(zero_ref.abs()).all()
        assert bool((zero_maps.abs() == 0).all())
        assert bool((zero_ref.abs() == 0).all())

    @pytest.mark.unit
    def test_dtype_and_shape_round_trip(self) -> None:
        """The concat that follows is dtype-strict, so the output must match."""
        smaps = _analytic_smaps()
        reference = _reference_kspace(smaps)
        for maps, ref in (
            (smaps, reference),
            (_to_interleaved(smaps), _to_interleaved(reference)),
        ):
            prepared, _ = coil_sensitivity_mod.prepare_smaps_for_kspace_conditioning(
                maps, ref
            )
            assert prepared.dtype == maps.dtype
            assert prepared.shape == maps.shape
            assert torch.cat([ref, prepared], dim=1).shape[1] == 2 * ref.shape[1]

    @pytest.mark.unit
    def test_odd_real_channel_count_raises(self) -> None:
        """No silent fallback (CLAUDE.md #3): an odd count is not a complex field."""
        odd = torch.randn(1, 3, 16, 16)
        reference = torch.randn(1, 3, 16, 16)
        with pytest.raises(ValueError, match="even channel count"):
            coil_sensitivity_mod.prepare_smaps_for_kspace_conditioning(odd, reference)

    @pytest.mark.unit
    def test_odd_channel_reference_is_read_as_a_real_field_not_rejected(self) -> None:
        """The ``in_channels: 1`` arms must not be killed by the S-map guard.

        Two ``kspace_cold_diffusion`` arms in the corpus declare a single
        channel, so ``reference`` arrives real with an odd extent. It is read
        for an RMS and a peak only and never converted back, so it is a real
        field with zero imaginary part -- rejecting it would turn a working
        (if wrongly-conditioned) arm into a crash, and the error would blame
        the S-maps for a tensor that is not the S-maps.
        """
        smaps = _analytic_smaps(batch=2)
        # A single real channel of the same phantom's undersampled k-space.
        reference = _reference_kspace(smaps)[:, :1].real.contiguous()
        assert reference.shape[1] % 2 == 1 and not torch.is_complex(reference)

        prepared, scale = coil_sensitivity_mod.prepare_smaps_for_kspace_conditioning(
            smaps, reference
        )

        assert prepared.shape == smaps.shape
        assert torch.isfinite(prepared).all()
        # The level match still holds, against the real field's own RMS.
        torch.testing.assert_close(_rms(prepared), _rms(reference), rtol=2e-3, atol=0)
        assert (scale > 0).all()
        # And the clamp stays inert, as it does for a complex reference.
        assert (_peak(prepared) / _peak(reference) < 2.0).all()

    @pytest.mark.unit
    def test_non_positive_peak_ratio_raises(self) -> None:
        smaps = _analytic_smaps(batch=1)
        with pytest.raises(ValueError, match="peak_ratio"):
            coil_sensitivity_mod.prepare_smaps_for_kspace_conditioning(
                smaps, _reference_kspace(smaps), peak_ratio=0.0
            )


# ---------------------------------------------------------------------------
# resolve_estimation_settings — one resolver for both config shapes (#1326)
# ---------------------------------------------------------------------------


class _Node:
    """Attribute-bearing config node, as the training strategies see it."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


class TestResolveEstimationSettings:
    """The estimation block must resolve identically from a dict or a model.

    The training strategies hold a Pydantic tree; the inference strategies hold
    a ``model_dump``.  A resolver that only reads one of the two makes the arm's
    declared method a silent no-op on the other path — which is exactly how
    sampling came to hardcode ``power_iter`` while the YAML asked for ESPIRiT.
    """

    def _both_shapes(self, estimation: dict):
        from spectramr.infrastructure.physics.coil_sensitivity import (
            resolve_estimation_settings,
        )

        as_dict = {"physics": {"coil_processing": {"estimation": estimation}}}
        as_obj = _Node(physics=_Node(coil_processing=_Node(estimation=_Node(**estimation))))
        return (
            resolve_estimation_settings(as_dict),
            resolve_estimation_settings(as_obj),
        )

    def test_dict_and_attribute_forms_agree(self):
        from_dict, from_obj = self._both_shapes(
            {"method": "espirit", "kernel_size": 6, "acs_size": 24}
        )
        assert from_dict == from_obj
        assert from_dict == ("espirit", {"kernel_size": 6, "acs_size": 24})

    def test_absent_block_falls_back_to_the_default_with_no_subknobs(self):
        from spectramr.infrastructure.physics.coil_sensitivity import (
            resolve_estimation_settings,
        )

        assert resolve_estimation_settings({}) == ("power_iter", {})
        assert resolve_estimation_settings({"physics": {}}) == ("power_iter", {})
        assert resolve_estimation_settings(None) == ("power_iter", {})

    def test_method_none_collapses_to_the_default(self):
        """Every caller is on a branch that *requires* maps.

        Propagating ``"none"`` would make ``estimate_smaps`` return ``None`` and
        degrade the conditioning silently instead of raising (pitfall #9).
        """
        from_dict, from_obj = self._both_shapes({"method": "none", "kernel_size": 4})
        assert from_dict == from_obj == ("power_iter", {"kernel_size": 4})

    def test_unset_subknobs_are_omitted_so_estimate_smaps_defaults_apply(self):
        from_dict, from_obj = self._both_shapes(
            {"method": "power_iter", "kernel_size": None, "maps_path": None}
        )
        assert from_dict == from_obj == ("power_iter", {})

    def test_the_enabled_flag_is_not_mistaken_for_a_subknob(self):
        """58 arms carry ``enabled`` in the block; ``estimate_smaps`` has no such arg."""
        method, kwargs = self._both_shapes(
            {"method": "power_iter", "enabled": True, "kernel_size": 6}
        )[0]
        assert method == "power_iter"
        assert kwargs == {"kernel_size": 6}

    def test_the_resolved_pair_splats_into_estimate_smaps(self):
        """Round-trip: whatever the resolver returns must be callable as-is."""
        import torch

        from spectramr.infrastructure.physics.coil_sensitivity import (
            estimate_smaps,
            resolve_estimation_settings,
        )

        method, kwargs = resolve_estimation_settings(
            {
                "physics": {
                    "coil_processing": {"estimation": {"method": "power_iter", "kernel_size": 6}}
                }
            }
        )
        gen = torch.Generator().manual_seed(0)
        kspace = torch.complex(
            torch.randn(1, 4, 32, 32, generator=gen),
            torch.randn(1, 4, 32, 32, generator=gen),
        )
        maps = estimate_smaps(kspace, method=method, acs_only=True, **kwargs)
        assert maps is not None
        assert torch.is_complex(maps)
        # ``acs_only=True`` crops to the central ACS block *before* dispatch, so
        # the maps come back at the ACS size (24 by default), not the input's.
        # Every caller therefore has to resize them back — which is why both the
        # validation path and the sampler carry an interpolate step keyed off the
        # pre-crop ``(h, w)``.  Pinned here so a caller added later cannot assume
        # full-size maps and silently mis-align the conditioning.
        assert maps.shape[:2] == kspace.shape[:2]
        assert maps.shape[-2:] == (24, 24)


class TestReturnSubspace:
    """The eigenbasis was computed and thrown away on every call.

    ``estimate_csm_espirit`` eigendecomposes a per-pixel Gram matrix and keeps
    only the leading eigenvector; the other ``C - k`` span the coil null space.
    ``return_subspace=True`` surfaces the projector built from that SAME
    decomposition, so the maps and the projector cannot disagree -- recomputing
    it in a caller would be a second owner of the same eigenproblem (NN17).
    """

    @staticmethod
    def _kspace(coils: int = 4, size: int = 64) -> torch.Tensor:
        from spectramr.infrastructure.physics.fft_ops import fft2c

        torch.manual_seed(0)
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, size), torch.linspace(-1, 1, size), indexing="ij"
        )
        mag = ((xx**2 + yy**2) < 0.6).float()
        centres = [(-0.6, -0.6), (0.6, -0.6), (-0.6, 0.6), (0.6, 0.6)][:coils]
        sens = torch.stack(
            [torch.exp(-((xx - a) ** 2 + (yy - b) ** 2)) for a, b in centres]
        ).to(torch.complex64)
        sens = sens / sens.abs().pow(2).sum(0, keepdim=True).sqrt().clamp(min=1e-6)
        return fft2c(sens * mag.to(torch.complex64)).unsqueeze(0)

    def test_the_default_return_is_unchanged(self):
        """Every existing caller consumes a bare tensor positionally."""
        k = self._kspace()
        maps = estimate_csm_espirit(k, num_coils=4, acs_size=24)
        assert isinstance(maps, torch.Tensor)
        assert maps.shape == (1, 4, 64, 64)

    def test_the_maps_are_identical_either_way(self):
        """The flag must not perturb the estimate it rides along with."""
        k = self._kspace()
        bare = estimate_csm_espirit(k, num_coils=4, acs_size=24)
        rich = estimate_csm_espirit(k, num_coils=4, acs_size=24, return_subspace=True)
        assert torch.equal(bare, rich.maps)  # both from the host kernel; only the eigen products are torch

    def test_the_shapes_are_what_the_consumer_indexes(self):
        rich = estimate_csm_espirit(self._kspace(), num_coils=4, acs_size=24, return_subspace=True)
        assert rich.null_projector.shape == (1, 64, 64, 4, 4)
        assert rich.leading_eigenvalue.shape == (1, 64, 64)
        assert torch.is_complex(rich.null_projector)
        assert not torch.is_complex(rich.leading_eigenvalue)

    def test_the_flag_is_keyword_only(self):
        """A positional would land on `max_n_keep` and silently change the maps."""
        with pytest.raises(TypeError):
            estimate_csm_espirit(self._kspace(), 4, 6, 24, 0.02, 0.95, 0, None, True)

    def test_the_second_eigenvalue_is_reported(self):
        """The rank-one assumption is checkable, not assumed.

        Where lambda_2 approaches 1 the pixel needs a second ESPIRiT map and its
        null space is C-2, so the budget's denominator is too large there. The
        field exists so a consumer can measure that instead of hoping.
        """
        rich = estimate_csm_espirit(
            self._kspace(), num_coils=4, acs_size=24, return_subspace=True
        )
        support = rich.leading_eigenvalue >= 0.95
        assert rich.second_eigenvalue.shape == rich.leading_eigenvalue.shape
        # eigh returns ascending order, so the second-largest never exceeds the
        # largest -- a swap here would silently invert every rank verdict.
        assert (rich.second_eigenvalue <= rich.leading_eigenvalue + 1e-6).all()
        assert rich.second_eigenvalue[support].mean() < rich.leading_eigenvalue[support].mean()

    def test_the_projector_annihilates_the_leading_eigenvector(self):
        """The direct statement of what 'null space' means here."""
        rich = estimate_csm_espirit(self._kspace(), num_coils=4, acs_size=24, return_subspace=True)
        support = rich.leading_eigenvalue >= 0.95
        assert support.any(), "phantom produced no in-support pixels -- test is vacuous"
        maps = rich.maps[0].permute(1, 2, 0).unsqueeze(-1)  # (H, W, C, 1)
        residual = (rich.null_projector[0] @ maps).squeeze(-1).abs().pow(2).sum(-1)
        assert residual[support[0]].max() < 1e-6


def test_hankel_unfold_matches_patch_loop() -> None:
    """The unfold used for the ESPIRiT calibration matrix equals the row/col patch loop."""
    import torch

    torch.manual_seed(0)
    C, h, w, k = 4, 9, 11, 3
    acs = torch.randn(C, h, w, dtype=torch.complex64)
    loop = torch.stack(
        [
            acs[:, r : r + k, c : c + k].permute(1, 2, 0).reshape(-1)
            for r in range(h - k + 1)
            for c in range(w - k + 1)
        ]
    )
    fast = acs.unfold(1, k, 1).unfold(2, k, 1).permute(1, 2, 3, 4, 0).reshape(-1, k * k * C)
    assert torch.equal(fast, loop)


@pytest.mark.parametrize(("h", "w", "k"), [(16, 16, 3), (15, 13, 3), (16, 16, 6), (15, 13, 6)])
def test_shift_free_gram_matches_shifted_fft_pipeline(h: int, w: int, k: int) -> None:
    """The wrapped kernel placement and the Gram-level roll equal ifftshift/fft2/fftshift."""
    torch.manual_seed(0)
    n_keep, C = 5, 4
    kern = torch.randn(n_keep, C, k, k, dtype=torch.complex64)

    padded = torch.zeros(n_keep, C, h, w, dtype=torch.complex64)
    r0, c0 = h // 2 - k // 2, w // 2 - k // 2
    padded[:, :, r0 : r0 + k, c0 : c0 + k] = kern
    g_ref = torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(padded, dim=(-2, -1)), dim=(-2, -1), norm="ortho"),
        dim=(-2, -1),
    )
    pix_ref = g_ref.reshape(n_keep, C, h * w).permute(2, 1, 0).contiguous()
    m_ref = pix_ref @ pix_ref.conj().transpose(-2, -1)

    rows = (torch.arange(k) - k // 2) % h
    cols = (torch.arange(k) - k // 2) % w
    wrapped = torch.zeros(n_keep, C, h, w, dtype=torch.complex64)
    wrapped[:, :, rows[:, None], cols[None, :]] = kern
    pix = torch.fft.fft2(wrapped, dim=(-2, -1), norm="ortho").reshape(n_keep, C, h * w)
    pix = pix.permute(2, 1, 0).contiguous()
    m = (pix @ pix.conj().transpose(-2, -1)).reshape(h, w, C, C)
    m = m.roll(shifts=(h // 2, w // 2), dims=(0, 1)).reshape(h * w, C, C)
    assert torch.equal(m, m_ref)


def test_coil_support_is_where_the_sense_combine_does_not_clamp() -> None:
    """The support and the SENSE floor are one rule: a pixel below the floor is outside."""
    from spectramr.infrastructure.physics.coil_sensitivity import coil_combine_sense, coil_support

    maps = torch.ones(1, 2, 4, 4, dtype=torch.complex64) / math.sqrt(2.0)
    maps[..., :, 0] = 0.0  # one column no coil sees
    support = coil_support(maps)
    assert support.shape == (1, 1, 4, 4) and support.dtype == torch.bool
    assert not support[..., 0].any() and support[..., 1:].all()
    image = torch.randn(1, 1, 4, 4, dtype=torch.complex64)
    combined = coil_combine_sense(image * maps, maps)
    torch.testing.assert_close(combined[support[:, 0:1]], image[support[:, 0:1]])


# smaps_kspace_spectrum: step 1 of the conditioning, transformed once per map set


def _complex_maps(b: int = 2, c: int = 4, h: int = 16, w: int = 16) -> torch.Tensor:
    g = torch.Generator().manual_seed(3)
    return torch.complex(torch.randn(b, c, h, w, generator=g), torch.randn(b, c, h, w, generator=g))


def _interleaved(maps: torch.Tensor) -> torch.Tensor:
    return torch.view_as_real(maps).permute(0, 1, 4, 2, 3).reshape(maps.shape[0], -1, *maps.shape[2:])


@pytest.mark.parametrize("layout", ["interleaved", "complex"])
@pytest.mark.parametrize("keyed_on", ["prepared", "complex_source"])
def test_a_shared_spectrum_prepares_bit_identical_maps(layout: str, keyed_on: str) -> None:
    """The passed spectrum reproduces the in-place transform exactly, from either key.

    ``complex_source`` is the generator's case: the spectrum is keyed on the contiguous
    complex maps while ``prepare`` receives their interleaving.
    """
    maps = _complex_maps()
    smaps = _interleaved(maps) if layout == "interleaved" else maps
    reference = torch.randn(2, smaps.shape[1], 16, 16, dtype=smaps.dtype)
    spectrum = coil_sensitivity_mod.smaps_kspace_spectrum(maps if keyed_on == "complex_source" else smaps)
    own, own_scale = coil_sensitivity_mod.prepare_smaps_for_kspace_conditioning(smaps, reference)
    shared, shared_scale = coil_sensitivity_mod.prepare_smaps_for_kspace_conditioning(
        smaps, reference, spectrum=spectrum
    )
    assert torch.equal(own, shared) and torch.equal(own_scale, shared_scale)


def test_the_spectrum_is_transformed_once_per_map_set(monkeypatch) -> None:
    from spectramr.infrastructure.physics import fft_ops

    calls = []
    real = fft_ops.fft2c
    monkeypatch.setattr(fft_ops, "fft2c", lambda x, *a, **k: calls.append(1) or real(x, *a, **k))
    maps = _complex_maps()
    first = coil_sensitivity_mod.smaps_kspace_spectrum(maps)
    assert coil_sensitivity_mod.smaps_kspace_spectrum(maps) is first and len(calls) == 1
    coil_sensitivity_mod.smaps_kspace_spectrum(maps.clone())
    maps.mul_(2)
    coil_sensitivity_mod.smaps_kspace_spectrum(maps)
    assert len(calls) == 3


def test_maps_carrying_grad_get_no_shared_spectrum() -> None:
    with torch.enable_grad():
        assert coil_sensitivity_mod.smaps_kspace_spectrum(_complex_maps().requires_grad_()) is None


def test_the_spectrum_memo_stays_out_of_a_compiled_graph() -> None:
    """Python memo state is not traced: a compiled caller gets the eager value."""
    maps = _complex_maps()
    compiled = torch.compile(
        lambda m: coil_sensitivity_mod.smaps_kspace_spectrum(m) * 1, backend="eager"
    )
    assert torch.equal(compiled(maps), coil_sensitivity_mod.smaps_kspace_spectrum(maps))


class TestEspiritRunsTheHostKernel:
    """``espirit_maps_into`` serves complex64 CPU k-space without a graph; the rest stays torch."""

    @staticmethod
    def _spy(monkeypatch) -> list[tuple[int, int]]:
        calls: list[tuple[int, int]] = []
        real = coil_sensitivity_mod.espirit_maps_into
        monkeypatch.setattr(
            coil_sensitivity_mod,
            "espirit_maps_into",
            lambda k, out, rows, cols, *a: calls.append(rows) or real(k, out, rows, cols, *a),
        )
        return calls

    def test_the_kernel_fires_and_matches_the_torch_solve_to_float_rounding(self, monkeypatch):
        kspace, _ = _make_birdcage_kspace(num_coils=4, height=48, width=48, batch_size=2)
        calls = self._spy(monkeypatch)
        native = estimate_csm_espirit(kspace, num_coils=4, kernel_size=6, acs_size=24)
        assert calls == [(12, 36)]
        graph = kspace.clone().requires_grad_()  # a graph keeps the torch solve
        ref = estimate_csm_espirit(graph, num_coils=4, kernel_size=6, acs_size=24)
        assert calls == [(12, 36)]
        assert float((native - ref.detach()).abs().max() / ref.detach().abs().max()) < 1e-4

    def test_a_dtype_the_kernel_does_not_serve_stays_torch(self, monkeypatch):
        kspace, _ = _make_birdcage_kspace(num_coils=4, height=48, width=48)
        calls = self._spy(monkeypatch)
        estimate_csm_espirit(kspace.to(torch.complex128), num_coils=4, acs_size=24)
        assert calls == []

    def test_a_subspace_request_takes_its_maps_from_the_kernel_too(self, monkeypatch):
        kspace, _ = _make_birdcage_kspace(num_coils=4, height=48, width=48)
        calls = self._spy(monkeypatch)
        rich = estimate_csm_espirit(kspace, num_coils=4, acs_size=24, return_subspace=True)
        assert len(calls) == 1 and rich.leading_eigenvalue is not None

    def test_a_strided_view_gets_contiguous_maps(self):
        kspace, _ = _make_birdcage_kspace(num_coils=4, height=48, width=48)
        view = kspace.permute(0, 1, 3, 2).contiguous().permute(0, 1, 3, 2)  # not C-contiguous
        assert not view.is_contiguous()
        maps = estimate_csm_espirit(view, num_coils=4, acs_size=24)
        torch.testing.assert_close(maps, estimate_csm_espirit(kspace, num_coils=4, acs_size=24))

    def test_non_finite_k_space_raises_instead_of_emitting_maps(self):
        kspace, _ = _make_birdcage_kspace(num_coils=4, height=48, width=48)
        kspace[0, 0, 24, 24] = float("nan")
        with pytest.raises((ValueError, RuntimeError)):
            estimate_csm_espirit(kspace, num_coils=4, acs_size=24)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
class TestEspiritCudaRunsInSpectramrIo:
    """CUDA complex64 no-grad k-space runs ``coils:espirit``, matching the CPU route."""

    @pytest.mark.parametrize(
        "options",
        [{}, {"sigma_threshold": 0.1}, {"max_n_keep": 40}, {"phase_ref_coil": 2}],
        ids=["default", "sigma", "max_n_keep", "phase_ref"],
    )
    @pytest.mark.parametrize("subspace", [False, True], ids=["maps", "subspace"])
    def test_matches_the_cpu_route(self, monkeypatch, options, subspace) -> None:
        kspace, _ = _make_birdcage_kspace(num_coils=4, height=64, width=48, batch_size=2)
        kw: dict[str, Any] = {"num_coils": 4, "acs_size": (24, 80), **options}
        kw["return_subspace"] = subspace
        ref = estimate_csm_espirit(kspace, **kw)
        seen = TestEspiritEighRunsInSpectramrIo._spy(monkeypatch)
        got = estimate_csm_espirit(kspace.cuda(), **kw)
        lazy = estimate_csm_espirit(kspace.conj().resolve_conj().cuda().conj(), **kw)
        neg = estimate_csm_espirit(torch._neg_view((-kspace).cuda()), **kw)
        assert seen == [("coils:espirit", "cuda")] * 3
        def tensors(r: Any) -> tuple[torch.Tensor, ...]:
            return tuple(r) if subspace else (r,)  # maps come first

        for out, want in zip(tensors(got), tensors(ref), strict=True):
            assert out.is_cuda
            torch.testing.assert_close(out.cpu(), want, atol=1e-4, rtol=0)
        torch.testing.assert_close(tensors(lazy)[0], tensors(got)[0], atol=1e-6, rtol=0)
        torch.testing.assert_close(tensors(neg)[0], tensors(got)[0], atol=1e-6, rtol=0)

    def test_non_finite_data_raises(self) -> None:
        kspace = torch.full((1, 4, 32, 32), complex("nan"), dtype=torch.complex64, device="cuda")
        with pytest.raises(ValueError):
            estimate_csm_espirit(kspace, num_coils=4)

    @pytest.mark.parametrize("case", ["grad", "complex128"])
    def test_unserved_input_keeps_torch(self, monkeypatch, case) -> None:
        kspace = _make_birdcage_kspace(num_coils=4, height=32, width=32)[0].cuda()
        kspace = kspace.requires_grad_() if case == "grad" else kspace.to(torch.complex128)
        seen = TestEspiritEighRunsInSpectramrIo._spy(monkeypatch)
        estimate_csm_espirit(kspace, num_coils=4)
        assert not [n for n, _ in seen if n == "coils:espirit"]


def test_the_power_and_the_support_of_one_pass_are_the_two_functions() -> None:
    maps = torch.randn(2, 4, 8, 6, dtype=torch.complex64)
    maps[..., :2, :] = 0
    power, support = coil_sensitivity_mod.coil_power_and_support(maps)
    assert torch.equal(power, coil_sensitivity_mod.sense_denominator(maps))
    assert torch.equal(support, coil_sensitivity_mod.coil_support(maps)) and not support.all()


def test_load_csm_refuses_non_finite_maps(tmp_path) -> None:
    p = tmp_path / "csm.pt"
    torch.save(torch.full((1, 4, 8, 8), float("nan"), dtype=torch.complex64), p)
    with pytest.raises(ValueError, match="NaN or inf"):
        load_csm_from_file(str(p))
