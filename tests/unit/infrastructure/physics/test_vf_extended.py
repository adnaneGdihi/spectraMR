"""Unit tests for the final 7 framework components.

Tests cover:
- 3 new field extractors (BlochSiegert, SSFP Banding, STEAM/SE)
- 2 new ML modules (DictionaryLearner, SpatiotemporalAttention)
- 2 new operators (RFModulation, NUFFTTrajectory)
"""


import torch

from spectramr.models.blocks.vf_modules import (
    MarkerDictionaryLearner,
    SpatiotemporalMarkerAttention,
)

# ────────────────────────────────────────────────────────────────────
# 1. BlochSiegertB1Estimator
# ────────────────────────────────────────────────────────────────────




# ────────────────────────────────────────────────────────────────────
# 2. SSFPBandingB0Estimator
# ────────────────────────────────────────────────────────────────────




# ────────────────────────────────────────────────────────────────────
# 3. STEAMSpinEchoB1Estimator
# ────────────────────────────────────────────────────────────────────




# ────────────────────────────────────────────────────────────────────
# 4. MarkerDictionaryLearner
# ────────────────────────────────────────────────────────────────────


class TestMarkerDictionaryLearner:
    """Tests for K-SVD sparse coding dictionary learner."""

    def test_shape(self) -> None:
        dl = MarkerDictionaryLearner(patch_size=4, num_atoms=16, sparsity=2)
        out = dl(torch.randn(1, 1, 16, 16))
        assert out.shape == (1, 1, 16, 16)

    def test_artifact_identification(self) -> None:
        """Identify_artifact_atoms should return boolean mask of correct size."""
        dl = MarkerDictionaryLearner(patch_size=4, num_atoms=8, sparsity=2)
        corrupted = torch.randn(1, 1, 16, 16)
        ideal = torch.randn(1, 1, 16, 16)
        mask = dl.identify_artifact_atoms(corrupted, ideal)
        assert mask.shape == (8,)
        assert mask.dtype == torch.bool

    def test_patch_extraction_roundtrip(self) -> None:
        dl = MarkerDictionaryLearner(patch_size=4, num_atoms=64, sparsity=4)
        img = torch.randn(1, 1, 16, 16)
        patches = dl._extract_patches(img)
        assert patches.shape == (16, 16)  # 4×4 patches from 16×16 image


# ────────────────────────────────────────────────────────────────────
# 5. SpatiotemporalMarkerAttention
# ────────────────────────────────────────────────────────────────────


class TestSpatiotemporalMarkerAttention:
    """Tests for cross-attention temporal noise subtraction."""

    def test_shape(self) -> None:
        sta = SpatiotemporalMarkerAttention(dim=32, num_heads=2, num_timepoints=8)
        out = sta(torch.randn(2, 1, 16, 16), torch.randn(2, 8))
        assert out.shape == (2, 1, 16, 16)

    def test_gradient_flow(self) -> None:
        sta = SpatiotemporalMarkerAttention(dim=32, num_heads=2, num_timepoints=8)
        x = torch.randn(1, 1, 8, 8, requires_grad=True)
        m = torch.randn(1, 8)
        out = sta(x, m)
        out.sum().backward()
        assert x.grad is not None

    def test_3d_marker_temporal(self) -> None:
        """Should handle [B, T, H_m, W_m] marker input."""
        sta = SpatiotemporalMarkerAttention(dim=16, num_heads=2, num_timepoints=4)
        out = sta(torch.randn(1, 1, 8, 8), torch.randn(1, 4, 3, 3))
        assert out.shape == (1, 1, 8, 8)


# ────────────────────────────────────────────────────────────────────
# 6. RFModulationOperator
# ────────────────────────────────────────────────────────────────────




# ────────────────────────────────────────────────────────────────────
# 7. NUFFTTrajectoryCalibrator
# ────────────────────────────────────────────────────────────────────
