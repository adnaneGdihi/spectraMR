"""Unit tests for Virtual Fiducial physics operators (vf_operators.py)."""

import pytest
import torch

from spectramr.infrastructure.physics.vf_operators import MarkerPriorProjection

# ────────────────────────────────────────────────────────────────────
# 1. MarkerPriorProjection
# ────────────────────────────────────────────────────────────────────


class TestMarkerPriorProjection:
    """Tests for MarkerPriorProjection operator."""

    def test_shape_preserved(self) -> None:
        mask = torch.zeros(1, 1, 16, 16)
        mask[:, :, 0:4, 0:4] = 1.0
        prior = torch.ones(1, 1, 16, 16) * 0.5
        proj = MarkerPriorProjection(mask, prior)
        x = torch.randn(2, 1, 16, 16)
        assert proj(x).shape == x.shape

    def test_marker_pixels_anchored(self) -> None:
        mask = torch.zeros(1, 1, 16, 16)
        mask[:, :, 0:4, 0:4] = 1.0
        prior = torch.ones(1, 1, 16, 16) * 0.5
        proj = MarkerPriorProjection(mask, prior)
        x = torch.randn(2, 1, 16, 16)
        out = proj(x)
        assert torch.allclose(
            out[:, :, 0:4, 0:4],
            prior[:, :, 0:4, 0:4].expand(2, -1, -1, -1),
        )

    def test_non_marker_pixels_unchanged(self) -> None:
        mask = torch.zeros(1, 1, 16, 16)
        mask[:, :, 0:4, 0:4] = 1.0
        prior = torch.ones(1, 1, 16, 16) * 0.5
        proj = MarkerPriorProjection(mask, prior)
        x = torch.randn(2, 1, 16, 16)
        out = proj(x)
        assert torch.allclose(out[:, :, 4:, 4:], x[:, :, 4:, 4:])

    def test_gradient_flows(self) -> None:
        mask = torch.zeros(1, 1, 8, 8)
        mask[:, :, 0:2, 0:2] = 1.0
        prior = torch.ones(1, 1, 8, 8) * 0.5
        proj = MarkerPriorProjection(mask, prior)
        x = torch.randn(1, 1, 8, 8, requires_grad=True)
        loss = proj(x).sum()
        loss.backward()
        assert x.grad is not None

    def test_multicoil_broadcast_single_marker_over_coils(self) -> None:
        """Regression (exp_vf_05 crash, smoke 2026-06-15): a single-marker
        real-stacked mask/prior (2ch = r/i) must project a multi-coil prediction
        (8ch = 4 coils x r/i) by tiling across coils — not raise
        'tensor a (2) must match tensor b (8)'. The marker is a data-independent
        reference grid, identical per coil, so tiling is the correct anchor."""
        mask = torch.zeros(1, 2, 16, 16)
        mask[:, :, 0:4, 0:4] = 1.0
        prior = torch.full((1, 2, 16, 16), 0.5)
        proj = MarkerPriorProjection(mask, prior)
        x = torch.randn(2, 8, 16, 16)
        out = proj(x)
        assert out.shape == x.shape
        # every coil's marker region anchored to the tiled prior (0.5)
        assert torch.allclose(out[:, :, 0:4, 0:4], torch.full((2, 8, 4, 4), 0.5))
        # non-marker pixels untouched
        assert torch.allclose(out[:, :, 4:, 4:], x[:, :, 4:, 4:])

    def test_raises_on_indivisible_channel_count(self) -> None:
        """No silent wrong-broadcast (pitfall #9): 3ch mask into 8ch x cannot be
        tiled cleanly, so it must raise rather than mis-anchor."""
        mask = torch.zeros(1, 3, 8, 8)
        prior = torch.zeros(1, 3, 8, 8)
        proj = MarkerPriorProjection(mask, prior)
        with pytest.raises((ValueError, RuntimeError)):
            proj(torch.randn(1, 8, 8, 8))


# ────────────────────────────────────────────────────────────────────
# 2. RigidKinematicOperator
# ────────────────────────────────────────────────────────────────────




# ────────────────────────────────────────────────────────────────────
# 3. B0PhaseOperator
# ────────────────────────────────────────────────────────────────────




# ────────────────────────────────────────────────────────────────────
# 4. GeometricWarpOperator
# ────────────────────────────────────────────────────────────────────




# ────────────────────────────────────────────────────────────────────
# 5. ToeplitzPSFOperator
# ────────────────────────────────────────────────────────────────────




# ────────────────────────────────────────────────────────────────────
# 6. NoisePreWhitening
# ────────────────────────────────────────────────────────────────────




# ────────────────────────────────────────────────────────────────────
# 7. MasterForwardChain
# ────────────────────────────────────────────────────────────────────




# ────────────────────────────────────────────────────────────────────
# 8. ADMMSolver
# ────────────────────────────────────────────────────────────────────
