"""Unit tests for no-reference and physics-based metrics."""

from __future__ import annotations

import math

import pytest
import torch

pytestmark = pytest.mark.unit

from spectramr.core.metrics.no_reference_metrics import (
    BRISQUE,
    NIQE,
    LaplacianVariance,
    TenengradVariance,
)
from spectramr.core.metrics.physics_nr_metrics import NEMASNR, GFactor
from spectramr.core.metrics.registry import MetricsRegistry


class TestTenengradVariance:
    """Tests for TenengradVariance metric."""

    def test_smoke(self) -> None:
        """Metric runs on a random tensor without error."""
        metric = TenengradVariance()
        img = torch.randn(1, 1, 64, 64)
        result = metric(img)
        assert isinstance(result, float)
        assert result >= 0.0

    def test_higher_for_sharp(self) -> None:
        """Sharp images should have higher Tenengrad than blurred."""
        metric = TenengradVariance()
        # Sharp: high-frequency checkerboard
        sharp = torch.zeros(1, 1, 64, 64)
        sharp[0, 0, ::2, ::2] = 1.0
        sharp[0, 0, 1::2, 1::2] = 1.0

        # Blurred: constant
        blurred = torch.ones(1, 1, 64, 64) * 0.5

        assert metric(sharp) > metric(blurred)

    def test_registered(self) -> None:
        """Metric should be in the registry."""
        assert MetricsRegistry.is_registered("tenengrad_variance")

    def test_2d_input(self) -> None:
        """Handles 2D input (no batch/channel dims)."""
        metric = TenengradVariance()
        result = metric(torch.randn(64, 64))
        assert isinstance(result, float)

    def test_properties(self) -> None:
        """Protocol properties are correct."""
        m = TenengradVariance()
        assert m.name == "tenengrad_variance"
        assert m.higher_is_better is True


class TestLaplacianVariance:
    """Tests for LaplacianVariance metric."""

    def test_smoke(self) -> None:
        metric = LaplacianVariance()
        result = metric(torch.randn(1, 1, 64, 64))
        assert isinstance(result, float)
        assert result >= 0.0

    def test_higher_for_edges(self) -> None:
        """Images with edges should have higher Laplacian variance."""
        metric = LaplacianVariance()
        edges = torch.zeros(1, 1, 64, 64)
        edges[0, 0, 30:34, :] = 1.0  # Horizontal edge

        smooth = torch.ones(1, 1, 64, 64) * 0.5

        assert metric(edges) > metric(smooth)

    def test_registered(self) -> None:
        assert MetricsRegistry.is_registered("laplacian_variance")


class TestNIQE:
    """Tests for NIQE metric."""

    def test_smoke(self) -> None:
        metric = NIQE(patch_size=32, stride=16)
        result = metric(torch.randn(1, 1, 128, 128).abs())
        assert isinstance(result, float)
        assert result >= 0.0

    def test_lower_is_better(self) -> None:
        m = NIQE()
        assert m.higher_is_better is False

    def test_registered(self) -> None:
        assert MetricsRegistry.is_registered("niqe")
        assert MetricsRegistry.is_registered("NIQE")

    def test_small_image(self) -> None:
        """Small images should not crash."""
        metric = NIQE(patch_size=32, stride=16)
        result = metric(torch.randn(16, 16).abs())
        assert isinstance(result, float)


class TestBRISQUE:
    """Tests for BRISQUE metric."""

    def test_smoke(self) -> None:
        metric = BRISQUE()
        result = metric(torch.randn(1, 1, 128, 128).abs())
        assert isinstance(result, float)
        assert result >= 0.0

    def test_lower_is_better(self) -> None:
        m = BRISQUE()
        assert m.higher_is_better is False

    def test_registered(self) -> None:
        assert MetricsRegistry.is_registered("brisque")

    def test_complex_input(self) -> None:
        """Handles 2-channel complex input."""
        metric = BRISQUE()
        result = metric(torch.randn(1, 2, 64, 64))
        assert isinstance(result, float)


class TestBRISQUEKurtosisLive:
    """Regression: BRISQUE's standardised-4th-moment (kurtosis) slot is live.

    Previously the kurtosis feature was guarded by ``hasattr(flat, 'kurtosis')``,
    which is never True for a ``torch.Tensor``, so the slot was a dead constant
    ``0.0``. The fix computes ``((fc / fstd) ** 4).mean()`` explicitly. These
    tests prove that the BRISQUE feature vector (and hence the score) now
    responds to the tail behaviour of the input.
    """

    @staticmethod
    def _near_gaussian() -> torch.Tensor:
        """A near-Gaussian image (MSCN kurtosis close to 3)."""
        torch.manual_seed(20260604)
        return torch.randn(1, 1, 128, 128)

    @staticmethod
    def _heavy_tailed() -> torch.Tensor:
        """A heavy-tailed / peaky image (large MSCN kurtosis).

        Mostly near-zero pixels with a sparse set of extreme spikes — this
        drives the standardised 4th moment far above the Gaussian value while
        keeping variance and mean comparable in magnitude.
        """
        torch.manual_seed(20260604)
        img = 0.01 * torch.randn(1, 1, 128, 128)
        # Sparse extreme spikes => heavy tails.
        spike = torch.rand(1, 1, 128, 128) > 0.97
        img = img + spike.float() * 50.0
        return img

    def test_feature_vector_differs_for_tail_behaviour(self) -> None:
        """The 36-D NSS feature vector differs between Gaussian vs heavy-tailed.

        If the kurtosis slot were still a constant 0.0 this difference would
        only reflect the other moments; the kurtosis-slot assertion below
        pins the regression to the formerly-dead slot.
        """
        metric = BRISQUE()
        f_gauss = metric._extract_nss_features(self._near_gaussian().float())
        f_heavy = metric._extract_nss_features(self._heavy_tailed().float())

        assert f_gauss.shape == f_heavy.shape
        assert not torch.allclose(f_gauss, f_heavy)

    def test_kurtosis_slot_is_not_dead_constant(self) -> None:
        """The kurtosis slot (index 2) is non-zero and tail-dependent.

        Feature layout per scale: var(0), mean(1), kurtosis(2), then paired
        products. Slot 2 is the scale-0 standardised 4th moment. A near-Gaussian
        MSCN gives a value near the Gaussian kurtosis (~3); a heavy-tailed image
        gives a markedly larger value. A dead constant 0.0 could produce neither.
        """
        metric = BRISQUE()
        kurt_gauss = metric._extract_nss_features(self._near_gaussian().float())[2]
        kurt_heavy = metric._extract_nss_features(self._heavy_tailed().float())[2]

        # No longer the dead constant 0.0.
        assert float(kurt_gauss) > 0.0
        assert float(kurt_heavy) > 0.0
        # Heavy tails => strictly larger standardised 4th moment.
        assert float(kurt_heavy) > float(kurt_gauss)
        # Gaussian slot should sit in a sane neighbourhood of the true value 3.
        assert 2.0 < float(kurt_gauss) < 5.0

    def test_score_differs_for_tail_behaviour(self) -> None:
        """The scalar BRISQUE score (feature norm) differs across tail regimes."""
        metric = BRISQUE()
        s_gauss = metric(self._near_gaussian())
        s_heavy = metric(self._heavy_tailed())
        assert isinstance(s_gauss, float)
        assert isinstance(s_heavy, float)
        assert abs(s_heavy - s_gauss) > 1e-6


class TestNEMASNR:
    """Tests for NEMA SNR metric."""

    def test_smoke(self) -> None:
        metric = NEMASNR()
        result = metric(torch.randn(1, 1, 64, 64).abs() + 0.5)
        assert isinstance(result, float)
        assert result >= 0.0

    def test_high_snr_for_clean(self) -> None:
        """Clean image with noise in background should measure SNR."""
        metric = NEMASNR()
        # Phantom: bright center, faint noise in corners
        clean = torch.zeros(64, 64)
        clean[16:48, 16:48] = 1.0  # Signal ROI
        clean[:5, :5] = torch.randn(5, 5).abs() * 0.01  # Background noise

        noisy = clean.clone()
        noisy[:5, :5] = torch.randn(5, 5).abs() * 0.5  # Much louder background
        noisy[:5, -5:] = torch.randn(5, 5).abs() * 0.5
        noisy[-5:, :5] = torch.randn(5, 5).abs() * 0.5
        noisy[-5:, -5:] = torch.randn(5, 5).abs() * 0.5

        assert metric(clean) > metric(noisy)

    def test_registered(self) -> None:
        assert MetricsRegistry.is_registered("nema_snr")

    def test_properties(self) -> None:
        m = NEMASNR()
        assert m.name == "nema_snr"
        assert m.higher_is_better is True


class TestGFactor:
    """Tests for G-Factor metric."""

    def test_smoke_no_smaps(self) -> None:
        """Without sensitivity maps the g-factor is unmeasured: NaN, not the ideal 1.0."""
        metric = GFactor()
        result = metric(torch.randn(1, 1, 64, 64))
        assert math.isnan(result)

    def test_registered(self) -> None:
        assert MetricsRegistry.is_registered("g_factor")

    def test_properties(self) -> None:
        m = GFactor()
        assert m.name == "g_factor"
        assert m.higher_is_better is False


# The pre-vectorisation NIQE patch loop, kept verbatim as the definition the batched path must match.
def _reference_fit(data: torch.Tensor) -> tuple[float, float, float, float]:
    flat = data.flatten()
    mean_val = flat.mean().item()
    var_val = flat.var().item()
    left = flat[flat < mean_val]
    right = flat[flat >= mean_val]
    left_var = left.var().item() if left.numel() > 1 else var_val
    right_var = right.var().item() if right.numel() > 1 else var_val
    return mean_val, var_val, left_var, right_var


def _reference_features(metric: NIQE, img: torch.Tensor) -> torch.Tensor:
    mscn = metric._compute_mscn(img)
    h, w = mscn.shape[-2], mscn.shape[-1]
    ps, st = metric.patch_size, metric.stride
    features_list = []
    for y in range(0, h - ps + 1, st):
        for x in range(0, w - ps + 1, st):
            patch = mscn[:, :, y : y + ps, x : x + ps]
            feats = list(_reference_fit(patch))
            for dy, dx in [(0, 1), (1, 0), (1, 1), (-1, 1)]:
                shifted = torch.roll(patch, shifts=(dy, dx), dims=(2, 3))
                feats.extend(list(_reference_fit(patch * shifted)))
            features_list.append(feats)
    if not features_list:
        return torch.zeros(1, 20, device=img.device)
    return torch.tensor(features_list, device=img.device, dtype=img.dtype)


def _reference_score(metric: NIQE, prediction: torch.Tensor) -> float:
    x = prediction.float()
    if x.dim() == 2:
        x = x.unsqueeze(0).unsqueeze(0)
    elif x.dim() == 3:
        x = x.unsqueeze(0)
    if x.shape[1] == 2:
        x = torch.sqrt(x[:, 0:1] ** 2 + x[:, 1:2] ** 2)
    elif x.shape[1] > 1:
        x = x.mean(dim=1, keepdim=True)
    features = _reference_features(metric, x)
    if features.shape[0] < 2:
        return 0.0
    mu = features.mean(dim=0)
    cov = torch.cov(features.T)
    cov += torch.eye(cov.shape[0], device=cov.device) * 1e-6
    diff = features - mu.unsqueeze(0)
    try:
        cov_inv = torch.linalg.inv(cov)
        mahal = torch.sqrt(torch.clamp((diff @ cov_inv * diff).sum(dim=1), min=0.0))
        return float(mahal.mean().item())
    except torch.linalg.LinAlgError:
        return float(features.var().item())


def _phantom(b: int, h: int, w: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    disk = ((xx**2 + yy**2) < 0.5).float() * (1.0 + 0.3 * xx)
    return (disk + 0.05 * torch.randn(b, 1, h, w, generator=g)).abs()


def _same(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or a == b


class TestNIQEBatchedParity:
    """The batched patch statistics reproduce the per-patch loop bit for bit on CPU.

    Exactness holds because every per-row reduction is the one CPU ``torch.var``
    performs on the compacted vector: a float32 mean, then a two-pass sum of squared
    deviations in float64.
    """

    @pytest.mark.parametrize(
        ("b", "h", "w", "ps", "st"),
        [
            (1, 128, 128, 32, 16),
            (2, 128, 128, 32, 16),  # patch statistics pool across the batch
            (1, 100, 70, 32, 16),  # strides that do not tile the image
            (1, 256, 256, 96, 48),  # production defaults
            (1, 200, 152, 96, 48),
            (3, 40, 40, 32, 16),  # a single patch, score 0.0
            (1, 16, 16, 32, 16),  # smaller than a patch, zeros(1, 20)
        ],
    )
    def test_features_and_score_match_the_loop(self, b, h, w, ps, st) -> None:
        metric = NIQE(patch_size=ps, stride=st)
        x = _phantom(b, h, w, seed=h * w + b)
        assert torch.equal(metric._extract_features(x), _reference_features(metric, x))
        assert _same(metric(x), _reference_score(metric, x))

    @pytest.mark.parametrize("const", [0.0, 0.1, 0.25, 1.0])
    def test_zero_variance_patches(self, const: float) -> None:
        metric = NIQE(patch_size=32, stride=16)
        x = _phantom(1, 96, 96, seed=3)
        x[..., :, :48] = const  # constant half: one side of the split holds equal values
        # On a side of equal values the loop reported the float32 rounding error of the
        # compacted side mean, squared (<= 1e-27 here); the batched mean is exact there.
        torch.testing.assert_close(
            metric._extract_features(x), _reference_features(metric, x), rtol=0, atol=1e-12
        )
        assert _same(metric(x), _reference_score(metric, x))

    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_non_finite_pixels(self, bad: float) -> None:
        metric = NIQE(patch_size=32, stride=16)
        x = _phantom(1, 80, 80, seed=5)
        x[0, 0, 40, 40] = bad
        new, ref = metric._extract_features(x), _reference_features(metric, x)
        assert torch.equal(new.isnan(), ref.isnan())
        assert torch.equal(new.nan_to_num(), ref.nan_to_num())
        assert _same(metric(x), _reference_score(metric, x))

    def test_two_channel_input(self) -> None:
        metric = NIQE(patch_size=32, stride=16)
        x = torch.randn(1, 2, 96, 64, generator=torch.Generator().manual_seed(7))
        assert _same(metric(x), _reference_score(metric, x))

    @pytest.mark.parametrize(
        "row",
        [
            [0.0] * 15 + [-1.0],  # one element left of the mean: falls back to the full variance
            [0.0] * 15 + [1.0],  # one element right of the mean
            [2.0] * 16,  # constant: nothing left of the mean
            [0.0, 1.0],
        ],
    )
    def test_degenerate_split_rows(self, row: list[float]) -> None:
        data = torch.tensor([row])
        new = NIQE._fit_rows(data)[0].tolist()
        ref = list(_reference_fit(data[0]))
        assert all(_same(a, b) for a, b in zip(new, ref, strict=True))

    def test_chunked_fit_matches_the_loop(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import spectramr.core.metrics.no_reference_metrics as nrm

        monkeypatch.setattr(nrm, "_NIQE_CHUNK_ELEMS", 1)  # one band of patch rows per chunk
        metric = NIQE(patch_size=32, stride=16)
        x = _phantom(2, 112, 80, seed=11)
        assert torch.equal(metric._extract_features(x), _reference_features(metric, x))
