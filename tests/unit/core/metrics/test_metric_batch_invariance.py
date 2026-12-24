"""A validation metric's batch value is the mean of its per-slice values.

Validation weights each batch by its sample count, so a pass aggregate equals the per-image mean
only if every metric's batch value is the mean of what each slice scores alone. Checked on a
heterogeneous batch (slices differ in intensity, noise and map support) for the metric set of
the SSDU arms, and against the batch-level formulas the Rep-BV and band metrics used before,
which agree with the per-slice ones at batch size 1.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.core.metrics import batch_memo
from spectramr.core.metrics.coil_manifold import (
    as_interleaved,
    coil_images,
    null_space_energy,
    unit_maps,
    weighted_mean,
)
from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.registry import MetricsRegistry
from spectramr.core.metrics.rep_bv_ops import align as _align
from spectramr.core.metrics.rep_spectral_bands import BAND_NAMES, band_masks
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

_C, _N, _B = 4, 32, 4

IMAGE = ("robust_mri_psnr", "clinical_ssim", "hfen", "mae", "mse", "psnr", "ssim")
SENSE = ("sense_psnr", "sense_ssim")
REP = ("reference_noise_corrected_mse", "rep_variance", "bias_squared", "nex_equivalent")
TERMS = ("corrected_mse", "bias_squared", "cross_power", "signal_deficit", "input_cross_power")
BAND = tuple(f"band_{t}_{b}" for t in TERMS for b in BAND_NAMES)


def _randn(*shape: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.complex(torch.randn(*shape, generator=gen), torch.randn(*shape, generator=gen))


def _maps(empty_slice: int | None = None) -> torch.Tensor:
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, _N), torch.linspace(-1, 1, _N), indexing="ij")
    out = []
    for b in range(_B):
        r = 0.6 + 0.1 * b  # support differs per slice, so a batch-wide weight would mix them
        centres = [(-0.7, -0.7), (0.7, -0.7), (-0.7, 0.7), (0.7, 0.7)]
        maps = torch.stack(
            [
                torch.exp(-((xx - a) ** 2 + (yy - c) ** 2)) * torch.exp(0.5j * (a * xx + c * yy))
                for a, c in centres
            ]
        ).to(torch.complex64)
        maps = maps / maps.abs().pow(2).sum(0, keepdim=True).sqrt()
        maps = maps * (xx.square() + yy.square() < r).to(maps.dtype)
        out.append(torch.zeros_like(maps) if b == empty_slice else maps)
    return torch.stack(out)


class _Scene:
    def __init__(self, empty_slice: int | None = None) -> None:
        self.maps = _maps(empty_slice)
        gain = torch.tensor([0.5, 1.0, 2.0, 4.0]).view(_B, 1, 1, 1)
        x = self.maps * gain * (1.0 + 0.5 * _randn(_B, 1, _N, _N, seed=0))
        noise = torch.tensor([0.05, 0.2, 0.1, 0.4]).view(_B, 1, 1, 1)
        self.ref = x + noise * _randn(_B, _C, _N, _N, seed=1)
        self.pred = x + 0.5 * noise * _randn(_B, _C, _N, _N, seed=2)
        self.alt = x + 0.5 * noise * _randn(_B, _C, _N, _N, seed=3)
        self.y = x + noise * _randn(_B, _C, _N, _N, seed=4)
        mag = x.abs().sum(1, keepdim=True)
        self.img_t = mag / mag.amax()
        self.img_p = (self.img_t + 0.05 * _randn(_B, 1, _N, _N, seed=5).real).clamp(0, 1)

    def k(self, images: torch.Tensor) -> torch.Tensor:
        return as_interleaved(fft2c(images))

    def call(self, name: str, idx) -> float:
        metric = MetricsRegistry.get(name)
        if name in IMAGE:
            return metric(self.img_p[idx], self.img_t[idx], data_range=1.0).item()
        ctx = MetricContext(
            coil_maps=self.maps[idx],
            pred_alt=self.k(self.alt[idx]),
            y_kspace=self.k(self.y[idx]),
        )
        extra = {"data_range": 4.0} if name in SENSE else {}  # SENSE magnitudes peak below 4
        return metric(self.k(self.pred[idx]), self.k(self.ref[idx]), context=ctx, **extra).item()


@pytest.fixture(autouse=True)
def _no_grad():
    batch_memo.clear()
    with torch.no_grad():
        yield
    batch_memo.clear()


@pytest.mark.parametrize("name", IMAGE + SENSE + REP + BAND)
def test_batch_value_is_mean_of_slices(name: str) -> None:
    scene = _Scene()
    singles = torch.tensor([scene.call(name, slice(b, b + 1)) for b in range(_B)])
    batch = scene.call(name, slice(None))
    if name == "nex_equivalent":  # averaged on the reciprocal scale
        expected = 1.0 / (1.0 / singles).mean().item()
    else:
        expected = singles.mean().item()
    assert batch == pytest.approx(expected, rel=1e-4, abs=1e-6)


@pytest.mark.parametrize(
    "name",
    ("reference_noise_corrected_mse", "bias_squared", *(n for n in BAND if "corrected" in n)),
)
def test_slice_without_map_support_is_left_out(name: str) -> None:
    scene = _Scene(empty_slice=1)
    singles = [scene.call(name, slice(b, b + 1)) for b in range(_B)]
    assert torch.isnan(torch.tensor(singles[1]))
    expected = torch.tensor(singles[:1] + singles[2:]).mean().item()
    assert scene.call(name, slice(None)) == pytest.approx(expected, rel=1e-4, abs=1e-6)


# The batch-level formulas these metrics used before; at batch size 1 they define the values.
def _energy(z):
    return (z.real.square() + z.imag.square()).sum(1)


def _ref_noise_trace(images, maps):
    residual, weights = null_space_energy(images, maps)
    return _C / (_C - 1) * weighted_mean(residual, weights)


def _ref_corrected(scene, idx):
    f, t = coil_images(scene.k(scene.pred[idx])), coil_images(scene.k(scene.ref[idx]))
    return _energy(f - _align(t, f)).mean() - _ref_noise_trace(t, scene.maps[idx])


def _ref_band_sums(values):
    b, h, w = values.shape
    return torch.einsum("bhw,khw->k", values, band_masks(h, w, values.device, values.dtype)) / (
        b * h * w
    )


def _ref_band_corrected(scene, idx):
    f = fft2c(scene.pred[idx])
    t = _align(fft2c(scene.ref[idx]), f)
    images, maps = ifft2c(t), scene.maps[idx]
    unit, norm2 = unit_maps(maps)
    residual = images - unit * (unit.conj() * images).sum(1, keepdim=True)
    spectrum = _energy(fft2c(residual * norm2.sqrt().unsqueeze(1)))
    noise = _ref_band_sums(spectrum) * (_C / (_C - 1) * norm2.numel() / norm2.sum())
    return _ref_band_sums(_energy(f - t)) - noise


@pytest.mark.parametrize("b", range(_B))
def test_single_slice_matches_batch_level_reference(b: int) -> None:
    scene = _Scene()
    idx = slice(b, b + 1)
    assert scene.call("reference_noise_corrected_mse", idx) == pytest.approx(
        _ref_corrected(scene, idx).item(), rel=1e-5
    )
    reference = _ref_band_corrected(scene, idx)
    for k, band in enumerate(BAND_NAMES):
        assert scene.call(f"band_corrected_mse_{band}", idx) == pytest.approx(
            reference[k].item(), rel=1e-5, abs=1e-7
        )


def test_memoised_terms_equal_fresh_ones() -> None:
    scene = _Scene()
    memoised = [scene.call(n, slice(None)) for n in SENSE + REP + BAND]
    fresh = []
    for n in SENSE + REP + BAND:
        batch_memo.clear()
        fresh.append(scene.call(n, slice(None)))
    assert memoised == fresh
