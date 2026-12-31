"""Unit tests for HFEN (High-Frequency Error Norm) metric.

Tests the LoG-filtered edge-preservation metric that proves clinical
edge fidelity beyond what PSNR/SSIM can measure.
"""

import pytest
import torch

from spectramr.core.metrics.hfen import HFENMetric, _log_kernel
from spectramr.core.metrics.registry import compute_metric, get_metric


class TestLoGKernel:
    """Tests for the Laplacian-of-Gaussian kernel builder."""

    def test_output_shape(self):
        """Kernel should be (1, 1, size, size)."""
        k = _log_kernel(size=15, sigma=1.5)
        assert k.shape == (1, 1, 15, 15)

    def test_zero_mean(self):
        """LoG kernel should be zero-mean after normalisation."""
        k = _log_kernel(size=15, sigma=1.5)
        assert k.mean().abs() < 1e-5

    def test_unit_energy(self):
        """Kernel should have approximately unit norm."""
        k = _log_kernel(size=15, sigma=1.5)
        assert abs(k.norm().item() - 1.0) < 1e-4


class TestHFENMetric:
    """Tests for the HFEN metric."""

    def test_identical_inputs_zero_hfen(self):
        """HFEN should be zero for identical images."""
        hfen = HFENMetric()
        x = torch.randn(1, 1, 64, 64)
        score = hfen(x, x)
        assert score == pytest.approx(0.0, abs=1e-5)

    def test_blurred_image_higher_hfen(self):
        """Blurred prediction should have higher HFEN than sharp."""
        hfen = HFENMetric()

        # Sharp target with edges
        target = torch.zeros(1, 1, 64, 64)
        target[:, :, 20:44, 20:44] = 1.0  # Square with sharp edges

        # Sharp prediction (close to target)
        pred_sharp = target.clone()
        pred_sharp[:, :, 20:44, 20:44] += torch.randn(1, 1, 24, 24) * 0.01

        # Blurred prediction (smoothed edges → worse)
        pred_blurred = torch.nn.functional.avg_pool2d(
            target, kernel_size=5, stride=1, padding=2,
        )

        hfen_sharp = hfen(pred_sharp, target)
        hfen_blurred = hfen(pred_blurred, target)

        assert hfen_blurred > hfen_sharp

    def test_lower_is_better(self):
        """higher_is_better should be False."""
        hfen = HFENMetric()
        assert hfen.higher_is_better is False

    def test_name_property(self):
        """Name should be 'hfen'."""
        hfen = HFENMetric()
        assert hfen.name == "hfen"

    def test_complex_input(self):
        """Complex inputs should be handled via magnitude."""
        hfen = HFENMetric()
        pred = torch.complex(torch.randn(1, 1, 32, 32), torch.randn(1, 1, 32, 32))
        target = torch.complex(torch.randn(1, 1, 32, 32), torch.randn(1, 1, 32, 32))
        score = hfen(pred, target)
        assert isinstance(score, torch.Tensor) and score.dim() == 0
        assert score >= 0

    def test_registry_resolution(self):
        """HFEN should be resolvable via get_metric."""
        metric = get_metric("hfen")
        assert isinstance(metric, HFENMetric)

    def test_compute_metric_convenience(self):
        """compute_metric("hfen", ...) should work."""
        x = torch.randn(1, 1, 32, 32)
        score = compute_metric("hfen", x, x)
        assert score == pytest.approx(0.0, abs=1e-5)

    def test_multichannel_input(self):
        """Multi-channel inputs should work."""
        hfen = HFENMetric()
        pred = torch.randn(2, 3, 32, 32)
        target = torch.randn(2, 3, 32, 32)
        score = hfen(pred, target)
        assert isinstance(score, torch.Tensor) and score.dim() == 0
        assert score >= 0


class TestHFENPerSlice:
    """Each slice is its own ratio; the batch value is the mean of the slices' ratios."""

    @staticmethod
    def _slices() -> torch.Tensor:
        g = torch.Generator().manual_seed(0)
        return torch.rand(2, 1, 32, 32, generator=g)

    def test_scaled_prediction_scores_abs_c_minus_one_per_slice(self):
        target = self._slices()
        scale = torch.tensor([0.5, 1.75]).view(2, 1, 1, 1)
        score = HFENMetric()(scale * target, target)
        assert float(score) == pytest.approx((0.5 + 0.75) / 2, rel=1e-5)

    def test_zero_prediction_scores_one(self):
        target = self._slices()
        assert float(HFENMetric()(torch.zeros_like(target), target)) == pytest.approx(1.0, rel=1e-6)

    def test_a_slice_does_not_depend_on_its_batch_mate(self):
        """The old ratio of batch sums weighted a slice by its LoG energy: a dim slice moved."""
        target = self._slices()
        target[1] *= 0.1  # a dim batch-mate
        pred = target + 0.05 * torch.randn(target.shape, generator=torch.Generator().manual_seed(1))
        metric = HFENMetric()
        alone = [float(metric(pred[i : i + 1], target[i : i + 1])) for i in range(2)]
        assert float(metric(pred, target)) == pytest.approx(sum(alone) / 2, rel=1e-5)
        pooled = (metric._apply_log(pred) - metric._apply_log(target)).abs().sum() / metric._apply_log(
            target
        ).abs().sum()
        assert float(pooled) != pytest.approx(sum(alone) / 2, rel=1e-2)

    def test_zero_target_is_nan_and_drops_out_of_a_mixed_batch(self):
        target = self._slices()
        pred = target * 1.5
        zero_batch = HFENMetric()(pred, torch.zeros_like(target))
        assert torch.isnan(zero_batch)
        target[0] = 0.0
        assert float(HFENMetric()(pred, target)) == pytest.approx(0.5, rel=1e-5)
        target[0] = 1e-10 * torch.rand_like(target[0])  # residue in air, not edges
        assert float(HFENMetric()(pred, target)) == pytest.approx(0.5, rel=1e-5)

    def test_depth_last_volume_is_scored_per_depth_slice(self):
        target = self._slices().permute(1, 2, 3, 0).unsqueeze(0)  # [1, 1, H, W, D=2]
        scale = torch.tensor([0.5, 1.75])
        assert float(HFENMetric()(target * scale, target)) == pytest.approx(0.625, rel=1e-5)
