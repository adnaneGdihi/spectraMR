"""The Wiener unobservable-error fractions, against closed forms and a dense eigh reference."""

from __future__ import annotations

import math

import pytest
import torch

from spectramr.core.metrics.coil_manifold import unit_maps
from spectramr.core.metrics.unobservable_error import LAMBDA_FLOOR, unobservable_fractions
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

pytestmark = pytest.mark.unit

D = torch.complex128  # fft2c computes in complex64, so closed forms hold to ~1e-7


def _smooth_maps(coils: int, h: int, w: int, dtype: torch.dtype = D) -> torch.Tensor:
    """Gaussian magnitude around a ring of coil centres, linear phase: smooth, non-unit."""
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, h, dtype=torch.float64),
        torch.linspace(-1, 1, w, dtype=torch.float64),
        indexing="ij",
    )
    maps = []
    for c in range(coils):
        a = 2 * math.pi * c / coils
        cy, cx = math.sin(a), math.cos(a)
        mag = torch.exp(-((y - cy) ** 2 + (x - cx) ** 2) / 1.5)
        maps.append(mag * torch.exp(1j * (0.8 * x * cx + 0.5 * y * cy + c)))
    return torch.stack(maps)[None].to(dtype)


def _lines(w: int, rate: int, centre: int = 0, start: int = 0) -> torch.Tensor:
    m = torch.zeros(w)
    m[start::rate] = 1
    if centre:
        m[w // 2 - centre // 2 : w // 2 + centre // 2] = 1
    return m


def _plane(lines: torch.Tensor, h: int) -> torch.Tensor:
    return lines.expand(1, 1, h, lines.shape[0]).clone()


def _combined(images: torch.Tensor, maps: torch.Tensor) -> torch.Tensor:
    unit, _ = unit_maps(maps)
    return (unit.conj() * images).sum(1)


def _cov(lam: float, target: torch.Tensor, maps: torch.Tensor) -> torch.Tensor:
    """White coil noise giving exactly ``lam`` = sigma^2 / tau^2 for unit maps."""
    tau2 = _combined(target, maps).abs().square().mean()
    return torch.eye(maps.shape[1], dtype=maps.dtype) * lam * tau2


def _dense_gram(maps: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    _, _, h, w = maps.shape
    unit, _ = unit_maps(maps)
    eye = torch.eye(h * w, dtype=maps.dtype).reshape(h * w, h, w)
    cols = (unit[0].conj() * ifft2c(mask[0] * fft2c(unit[0] * eye[:, None]))).sum(1)
    return cols.reshape(h * w, h * w).T


def _basis_probes(n_pix: int, h: int, w: int) -> torch.Tensor:
    """sqrt(N) e_i, one per sample: the pooled estimator then returns the exact trace."""
    return (math.sqrt(n_pix) * torch.eye(n_pix, dtype=D)).reshape(n_pix, h, w)


def _case(coils: int = 4, h: int = 8, w: int = 8, seed: int = 0) -> tuple:
    g = torch.Generator().manual_seed(seed)
    maps = _smooth_maps(coils, h, w)
    target = maps * torch.randn(1, 1, h, w, generator=g, dtype=D)
    error = torch.randn(1, h, w, generator=g, dtype=D)
    unit, _ = unit_maps(maps)
    return maps, target, target + unit * error[:, None], error


def test_one_uniform_coil_reduces_to_the_mask_split():
    h, w, lam = 8, 16, 1e-2
    maps = torch.ones(1, 1, h, w, dtype=D)
    mask = _plane(_lines(w, 3, centre=2, start=1), h)
    g = torch.Generator().manual_seed(1)
    target = torch.randn(1, 1, h, w, generator=g, dtype=D)
    error = torch.randn(1, 1, h, w, generator=g, dtype=D)
    k = fft2c(error)
    e_s, e_u = (mask * k).abs().square().sum(), ((1 - mask) * k).abs().square().sum()
    expected = (e_u + lam / (1 + lam) * e_s) / (e_s + e_u)
    f, *_ = unobservable_fractions(target + error, target, maps, mask, _cov(lam, target, maps))
    assert f.item() == pytest.approx(expected.item(), abs=1e-6)


@pytest.mark.parametrize("lam", [1e-3, 1e-2, 0.3])
def test_full_sampling_gives_lambda_over_one_plus_lambda(lam):
    maps, target, pred, _ = _case(coils=3, h=16, w=16)
    mask = torch.ones(1, 1, 16, 16)
    f, f_white, *_ = unobservable_fractions(pred, target, maps, mask, _cov(lam, target, maps))
    assert f.item() == pytest.approx(lam / (1 + lam), rel=1e-6)
    assert f_white.item() == pytest.approx(lam / (1 + lam), rel=1e-6)


def test_two_coil_pairs_decouple_into_the_closed_form():
    h, w, t, lam = 4, 16, 0.7, 1e-2
    maps = torch.zeros(1, 2, h, w, dtype=D)
    maps[0, 0, :, : w // 2] = 1
    maps[0, 0, :, w // 2 :] = math.cos(t)
    maps[0, 1, :, w // 2 :] = math.sin(t)
    # Even lines under centred fft2c couple x and x + W/2 with sign +: G = [[1, c], [c, 1]] / 2.
    mask = _plane(_lines(w, 2, start=0), h)
    g = torch.Generator().manual_seed(3)
    target = maps * torch.randn(1, 1, h, w, generator=g, dtype=D)
    error = torch.randn(1, h, w, generator=g, dtype=D)
    e1, e2 = error[..., : w // 2], error[..., w // 2 :]
    mu_plus, mu_minus = (1 + math.cos(t)) / 2, (1 - math.cos(t)) / 2
    plus = (e1 + e2).abs().square().sum() / 2
    minus = (e1 - e2).abs().square().sum() / 2
    expected = (plus * lam / (mu_plus + lam) + minus * lam / (mu_minus + lam)) / (plus + minus)
    f, *_ = unobservable_fractions(
        target + maps * error[:, None], target, maps, mask, _cov(lam, target, maps)
    )
    assert f.item() == pytest.approx(expected.item(), abs=1e-6)
    # The white fraction is the mean of the two eigen-weights, read exactly with basis probes.
    n = h * w
    rep = (n, 1, 1, 1)
    _, f_white, *_ = unobservable_fractions(
        target.repeat(rep),
        target.repeat(rep),
        maps.repeat(rep),
        mask,
        _cov(lam, target, maps),
        probe=_basis_probes(n, h, w),
    )
    white = (lam / (mu_plus + lam) + lam / (mu_minus + lam)) / 2
    assert f_white.item() == pytest.approx(white, abs=1e-6)


def test_planted_exact_null_reads_one():
    h, w = 16, 16
    g = torch.Generator().manual_seed(4)
    mag = 0.3 + torch.rand(1, 1, h, w, generator=g, dtype=torch.float64)
    maps = (mag * torch.exp(1j * torch.rand(1, 1, h, w, generator=g, dtype=torch.float64))).to(D)
    mask = _plane(_lines(w, 4, centre=2), h)
    target = maps * torch.randn(1, 1, h, w, generator=g, dtype=D)
    unmeasured = (1 - mask) * torch.randn(1, 1, h, w, generator=g, dtype=D)
    pred = target + ifft2c(unmeasured)
    f, *_ = unobservable_fractions(pred, target, maps, mask, _cov(1e-2, target, maps))
    assert f.item() == pytest.approx(1.0, abs=1e-6)


def test_matches_a_dense_eigh_reference_on_smooth_maps():
    h = w = 8
    lam = 1e-2
    maps, target, pred, error = _case(coils=4, h=h, w=w)
    mask = _plane(_lines(w, 4, centre=2), h).to(D)
    evals, evecs = torch.linalg.eigh(_dense_gram(maps, mask))
    coeff = (evecs.conj().T @ error.reshape(-1)).abs().square()
    expected = (coeff * lam / (evals + lam)).sum() / coeff.sum()
    f, *_ = unobservable_fractions(pred, target, maps, mask, _cov(lam, target, maps))
    assert f.item() == pytest.approx(expected.item(), abs=1e-4)
    n, rep = h * w, (h * w, 1, 1, 1)
    _, f_white, *_ = unobservable_fractions(
        target.repeat(rep),
        target.repeat(rep),
        maps.repeat(rep),
        mask,
        _cov(lam, target, maps),
        probe=_basis_probes(n, h, w),
    )
    assert f_white.item() == pytest.approx((lam / (evals + lam)).mean().item(), abs=1e-4)


def test_iteration_count_has_converged_in_float32_at_the_floor():
    h = w = 64
    g = torch.Generator().manual_seed(5)
    maps = _smooth_maps(4, h, w, torch.complex64)
    mask = _plane(_lines(w, 8, centre=4), h)
    target = maps * torch.randn(1, 1, h, w, generator=g, dtype=torch.complex64)
    pred = target + maps * torch.randn(1, 1, h, w, generator=g, dtype=torch.complex64)
    cov = _cov(LAMBDA_FLOOR * 1.01, target, maps)
    f = [
        unobservable_fractions(pred, target, maps, mask, cov, iterations=k)[0]
        for k in (32, 64, 128)
    ]
    assert abs(f[1].item() - f[2].item()) < 1e-3
    assert f[0].item() <= f[1].item() + 1e-5  # Gauss-quadrature lower bound: nondecreasing in k


def test_monotone_in_lambda_and_nan_below_the_floor():
    maps, target, pred, _ = _case(coils=4, h=16, w=16)
    mask = _plane(_lines(16, 4, centre=2), 16)
    values = [
        unobservable_fractions(pred, target, maps, mask, _cov(lam, target, maps))[0].item()
        for lam in (1e-3, 1e-2, 1e-1, 1.0)
    ]
    assert values == sorted(values)
    low = unobservable_fractions(pred, target, maps, mask, _cov(LAMBDA_FLOOR / 2, target, maps))
    assert torch.isnan(low[0]) and torch.isnan(low[1])


def test_never_acquirable_lines_count_as_observed():
    h, w, lam = 8, 16, 1e-2
    maps = torch.ones(1, 1, h, w, dtype=D)
    mask = _plane(_lines(w, 2, centre=2), h)
    acquirable = torch.ones(1, h, w, dtype=torch.bool)
    acquirable[..., -3:] = False
    g = torch.Generator().manual_seed(6)
    target = torch.randn(1, 1, h, w, generator=g, dtype=D)
    planted = torch.zeros(1, 1, h, w, dtype=D)
    planted[..., -3:] = torch.randn(1, 1, h, 3, generator=g, dtype=D)
    planted = planted * (1 - mask)  # unsampled AND never acquirable
    pred = target + ifft2c(planted)
    cov = _cov(lam, target, maps)
    f_acq, *_ = unobservable_fractions(pred, target, maps, mask, cov, acquirable)
    f_all, *_ = unobservable_fractions(pred, target, maps, mask, cov)
    assert f_acq.item() == pytest.approx(lam / (1 + lam), abs=1e-6)
    assert f_all.item() == pytest.approx(1.0, abs=1e-6)


def test_degenerate_inputs_are_nan():
    maps, target, _, _ = _case()
    mask = _plane(_lines(8, 2), 8)
    cov = _cov(1e-2, target, maps)
    assert torch.isnan(unobservable_fractions(target, target, maps, mask, cov)[0])
    zero = torch.zeros_like(target)
    assert torch.isnan(unobservable_fractions(target, zero, maps, mask, cov)[0])
    not_pd = -torch.eye(4, dtype=D)
    assert torch.isnan(unobservable_fractions(target * 1.1, target, maps, mask, not_pd)[0])


def test_per_sample_masks_and_acquirable_stay_per_sample():
    h, w, lam = 8, 16, 1e-2
    g = torch.Generator().manual_seed(7)
    maps = torch.ones(2, 1, h, w, dtype=D)
    target = torch.randn(2, 1, h, w, generator=g, dtype=D)
    pred = target + torch.randn(2, 1, h, w, generator=g, dtype=D)
    mask = torch.stack([_lines(w, 2), _lines(w, 3, start=1)])[:, None].expand(2, h, w).clone()
    acquirable = torch.ones(2, h, w, dtype=torch.bool)
    acquirable[0, :, -3:] = False
    cov = _cov(lam, target, maps)
    batch, *_ = unobservable_fractions(pred, target, maps, mask, cov, acquirable)
    parts = [
        unobservable_fractions(
            pred[i : i + 1], target[i : i + 1], maps[i : i + 1], mask[i], cov, acquirable[i]
        )[0]
        for i in range(2)
    ]
    # The pooled value is the energy-weighted mean of the per-sample ones (quad = f E).
    energy = [(pred[i] - target[i]).abs().square().sum() for i in range(2)]
    pooled = (parts[0] * energy[0] + parts[1] * energy[1]) / (energy[0] + energy[1])
    assert batch.item() == pytest.approx(pooled.item(), abs=1e-6)


def test_an_invalid_sample_leaves_the_pooled_sums_and_is_counted():
    """One slice below the floor: the batch reads the other slice, at valid fraction 1/2."""
    maps, target, pred, _ = _case(coils=4, h=16, w=16)
    mask = _plane(_lines(16, 4, centre=2), 16)
    cov = _cov(1e-2, target, maps)
    alone = unobservable_fractions(pred, target, maps, mask, cov)
    pair = (torch.cat([pred, 1e3 * pred]), torch.cat([target, 1e3 * target]))
    both = unobservable_fractions(*pair, maps.repeat(2, 1, 1, 1), mask, cov)
    assert both[0].item() == pytest.approx(alone[0].item(), rel=1e-5)
    assert both[3].item() == pytest.approx(0.5)
    assert alone[3].item() == pytest.approx(1.0)
