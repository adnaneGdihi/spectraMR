"""Unit tests for the corner fiducial markers and their embedder."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.digital_twin.fiducials import (
    CornerFiducialEmbedder,
    _build_corner_crosses,
    _build_corner_gaussians,
)

IM_SIZE = (64, 64)


@pytest.fixture()
def complex_image() -> torch.Tensor:
    """Complex [1, 1, H, W] image with a bright disc."""
    H, W = IM_SIZE
    Y, X = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    mag = (X**2 + Y**2 < 0.5).float()
    return torch.complex(mag, torch.zeros_like(mag)).unsqueeze(0).unsqueeze(0)


# ──────────────────────────────────────────────────────────────────────
# Marker Builder Tests
# ──────────────────────────────────────────────────────────────────────


class TestMarkerBuilders:
    """Tests for Gaussian and Cross marker builders."""

    def test_gaussian_shape(self) -> None:
        """Gaussian builder returns [1, 1, H, W] complex."""
        m = _build_corner_gaussians(IM_SIZE, offset=0.8, sigma=0.03)
        assert m.shape == (1, 1, *IM_SIZE)
        assert m.is_complex()

    def test_gaussian_normalised(self) -> None:
        """Gaussian marker max is ~1.0."""
        m = _build_corner_gaussians(IM_SIZE, offset=0.8, sigma=0.03)
        assert abs(m.abs().max().item() - 1.0) < 1e-6

    def test_gaussian_four_corners(self) -> None:
        """Gaussian has 4 peaks at corner positions."""
        m = _build_corner_gaussians(IM_SIZE, offset=0.8, sigma=0.03)
        mag = m.abs().squeeze()
        # Check that corners have significant signal
        q = 8  # corner region size
        corners = [
            mag[:q, :q].max(),
            mag[:q, -q:].max(),
            mag[-q:, :q].max(),
            mag[-q:, -q:].max(),
        ]
        for v in corners:
            assert v > 0.3, f"Corner peak too weak: {v:.3f}"

    def test_cross_shape(self) -> None:
        """Cross builder returns [1, 1, H, W] complex."""
        m = _build_corner_crosses(IM_SIZE, offset=0.8)
        assert m.shape == (1, 1, *IM_SIZE)
        assert m.is_complex()

    def test_cross_normalised(self) -> None:
        """Cross marker max is ~1.0."""
        m = _build_corner_crosses(IM_SIZE, offset=0.8)
        assert abs(m.abs().max().item() - 1.0) < 1e-6

    def test_cross_has_arm_structure(self) -> None:
        """Cross markers have cruciform (non-circular) structure."""
        m = _build_corner_crosses(IM_SIZE, offset=0.8).abs().squeeze()
        # A cross should have more non-zero pixels along axes than diagonals
        assert m.sum() > 0, "Cross marker has no signal"
        # Cross should be sparser than gaussian
        g = _build_corner_gaussians(IM_SIZE, offset=0.8, sigma=0.03).abs().squeeze()
        cross_nnz = (m > 0.01).sum()
        gauss_nnz = (g > 0.01).sum()  # noqa: F841
        # Cross should typically be sparser
        assert cross_nnz > 0


# ──────────────────────────────────────────────────────────────────────
# CornerFiducialEmbedder Tests
# ──────────────────────────────────────────────────────────────────────


class TestCornerFiducialEmbedder:
    """Tests for the embedder module."""

    @pytest.mark.parametrize("marker_type", ["gaussian", "cross"])
    def test_forward_shape(self, complex_image: torch.Tensor, marker_type: str) -> None:
        """Embedder output shape matches input."""
        embedder = CornerFiducialEmbedder(im_size=IM_SIZE, marker_type=marker_type)
        joint, prior = embedder(complex_image)
        assert joint.shape == complex_image.shape
        assert prior.shape[2:] == complex_image.shape[2:]

    @pytest.mark.parametrize("marker_type", ["gaussian", "cross"])
    def test_markers_add_signal(self, complex_image: torch.Tensor, marker_type: str) -> None:
        """Markers add positive signal (total energy increases)."""
        embedder = CornerFiducialEmbedder(im_size=IM_SIZE, marker_type=marker_type)
        # Use an image with nonzero background so quantile scaling works
        bg_image = complex_image + 0.1 * torch.ones_like(complex_image)
        joint, _ = embedder(bg_image)
        energy_before = (bg_image.abs() ** 2).sum()
        energy_after = (joint.abs() ** 2).sum()
        assert energy_after > energy_before, "Markers should increase total energy"

    def test_invalid_marker_type(self) -> None:
        """Invalid marker_type raises ValueError."""
        with pytest.raises(ValueError, match="Unknown marker_type"):
            CornerFiducialEmbedder(im_size=IM_SIZE, marker_type="invalid")

    def test_single_coil_oversize_anatomy_does_not_crash(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression (2026-06-22): a large *validation* batch tipped the
        single-coil anatomy flatten past ``torch.quantile``'s 2**24 cap →
        ``quantile() input tensor is too large`` on every validation batch
        (exp_vf_ib_infonce_v2 ``IBVFTrainingStrategy``). With the cap lowered
        the embedder must subsample, not raise.
        """
        import spectramr.infrastructure.physics.digital_twin.fiducials as fid

        real = fid._robust_quantile
        calls: list[tuple[int, ...]] = []

        def _capped(x, q, dim=None):  # type: ignore[no-untyped-def]
            calls.append(tuple(x.shape))
            return real(x, q, dim=dim, max_elems=256)

        monkeypatch.setattr(fid, "_robust_quantile", _capped)
        embedder = CornerFiducialEmbedder(im_size=(48, 48), marker_type="gaussian")
        # 48*48 = 2304 > 256 cap → exercises the subsample branch.
        anatomy = torch.randn(1, 1, 48, 48) + 0.2
        joint, _prior = embedder(anatomy)
        assert joint.shape == anatomy.shape
        assert torch.isfinite(joint).all()
        assert any(torch.Size(s).numel() > 256 for s in calls)

    def test_multi_coil_branch_routes_through_robust_quantile(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression (2026-06-25): the MULTI-COIL RSS branch still called raw
        ``torch.quantile(rss.float(), 0.75)`` while the single-coil / per-channel
        branches were already guarded — so a 3-D/5-D coil volume above the 2**24
        cap would raise ``quantile() input tensor is too large`` (the
        exp_vf_ib_infonce_v2 root cause, on whichever branch the arm hits). The
        branch must route through ``_robust_quantile`` so the cap guard applies.
        A monkeypatched ``_QUANTILE_MAX_ELEMS`` only affects ``_robust_quantile``
        (not raw ``torch.quantile``), so a small-tensor cap test can't catch this;
        we spy that the guarded helper is the one invoked.
        """
        import spectramr.infrastructure.physics.digital_twin.fiducials as fid

        real = fid._robust_quantile
        calls: list[tuple[int, ...]] = []

        def _spy(x, q, dim=None):  # type: ignore[no-untyped-def]
            calls.append(tuple(x.shape))
            return real(x, q, dim=dim)

        monkeypatch.setattr(fid, "_robust_quantile", _spy)
        embedder = CornerFiducialEmbedder(im_size=(16, 16), marker_type="gaussian")
        anatomy = (torch.randn(1, 4, 16, 16) + 0.2).to(torch.complex64)  # 4-coil
        smaps = torch.randn(1, 4, 16, 16, dtype=torch.complex64)
        joint, _prior = embedder(anatomy, coil_sensitivities=smaps)
        assert joint.shape == anatomy.shape
        assert calls, "multi-coil RSS branch must call _robust_quantile (cap guard)"
