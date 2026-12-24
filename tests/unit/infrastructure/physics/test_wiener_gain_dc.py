"""Unit tests for :mod:`spectramr.infrastructure.physics.wiener_gain_dc`.

Each test pins one limit the layer's docstring states: hard DC as the noise
vanishes, prediction-only off the support, a planted gain recovered, and the
blend computed on linear rather than log1p-compressed k-space.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.data.normalization.kspace_log import compress_kspace_log
from spectramr.infrastructure.physics.wiener_gain_dc import WienerGainDataConsistency

B, C, H, W = 2, 2, 32, 32


def _stack(z: torch.Tensor) -> torch.Tensor:
    return torch.stack([z.real, z.imag], dim=2).flatten(1, 2)


def _paired(x: torch.Tensor) -> torch.Tensor:
    return torch.complex(x[:, 0::2], x[:, 1::2])


def _case(seed: int = 0, noise: float = 0.0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, C, H, W, dtype=torch.complex64, generator=g) * 10.0
    y = x + noise * torch.randn(B, C, H, W, dtype=torch.complex64, generator=g)
    mask = (torch.rand(B, 1, H, W, generator=g) < 0.5).float()
    mask[..., H // 2 - 2 : H // 2 + 2, :] = 1.0  # a measured centre for the gain fit
    return x, y * mask, mask


def test_reduces_to_hard_dc_as_noise_vanishes():
    x, y, mask = _case()
    layer = WienerGainDataConsistency(log_scaled=False, learnable_beta=False)
    out = _paired(layer(_stack(x * 1.3), _stack(y), mask, is_kspace_domain=True, noise_sigma=1e-6))
    measured = mask.bool().expand_as(out)
    torch.testing.assert_close(out[measured], y[measured], rtol=1e-4, atol=1e-4)


def test_trust_weight_carries_no_gradient_into_the_prediction():
    """The signal-power numerator is detached, so w cannot steer k_pred."""
    layer = WienerGainDataConsistency(log_scaled=False, beta=0.5, learnable_beta=False)
    captured = {}
    original = layer._compute_lambda

    def spy(*args, **kwargs):
        lam = original(*args, **kwargs)
        captured["lam"] = lam
        return lam

    layer._compute_lambda = spy
    torch.manual_seed(0)
    y = torch.randn(1, 2, 32, 32)
    obs = torch.zeros(1, 1, 32, 32)
    obs[..., 8:24, :] = 1.0
    k = torch.randn(1, 2, 32, 32, requires_grad=True)
    layer(k, y, obs, is_kspace_domain=True)
    assert not captured["lam"].requires_grad


def test_unmeasured_bins_are_the_gain_scaled_prediction():
    x, y, mask = _case(noise=1.0)
    pred = x * 0.7
    layer = WienerGainDataConsistency(log_scaled=False)
    out = _paired(layer(_stack(pred), _stack(y), mask, is_kspace_domain=True))
    alpha = layer.fit_gain(pred, y, mask.bool())
    unmeasured = ~mask.bool().expand_as(out)
    torch.testing.assert_close(out[unmeasured], (pred * alpha)[unmeasured], rtol=1e-4, atol=1e-4)


def test_fit_gain_recovers_a_planted_gain():
    x, _, mask = _case()
    layer = WienerGainDataConsistency(log_scaled=False)
    alpha = layer.fit_gain(x / 1.6, x, mask.bool())
    torch.testing.assert_close(alpha.flatten(), torch.full((B,), 1.6), rtol=1e-4, atol=1e-4)


def test_gain_is_clamped_and_detached():
    x, _, mask = _case()
    layer = WienerGainDataConsistency(log_scaled=False, gain_bounds=(0.5, 2.0))
    pred = (x / 10.0).requires_grad_(True)
    alpha = layer.fit_gain(pred, x, mask.bool())
    assert torch.all(alpha == 2.0)
    assert not alpha.requires_grad


def test_blend_is_computed_on_linear_kspace():
    """Same data, compressed or not, must give the same LINEAR output."""
    x, y, mask = _case(noise=2.0)
    pred = x * 0.9
    lin = WienerGainDataConsistency(log_scaled=False, learnable_beta=False)
    logd = WienerGainDataConsistency(log_scaled=True, learnable_beta=False)
    out_lin = lin(_stack(pred), _stack(y), mask, is_kspace_domain=True)
    out_log = logd(
        compress_kspace_log(_stack(pred), channel_dim=1),
        compress_kspace_log(_stack(y), channel_dim=1),
        mask,
        is_kspace_domain=True,
    )
    torch.testing.assert_close(
        out_log, compress_kspace_log(out_lin, channel_dim=1), rtol=1e-3, atol=1e-4
    )


def test_noisy_bins_trust_the_prediction_more():
    """At low SNR the output moves toward the prediction, never past the measurement."""
    x, y, mask = _case(noise=20.0)
    layer = WienerGainDataConsistency(log_scaled=False, learnable_beta=False)
    out = _paired(layer(_stack(x), _stack(y), mask, is_kspace_domain=True))
    measured = mask.bool().expand_as(out)
    err_out = (out - x)[measured].abs().pow(2).mean()
    err_hard = (y - x)[measured].abs().pow(2).mean()
    assert err_out < err_hard


def test_beta_receives_a_gradient():
    x, y, mask = _case(noise=5.0)
    layer = WienerGainDataConsistency(log_scaled=False)
    out = layer(_stack(x), _stack(y), mask, is_kspace_domain=True)
    out.square().sum().backward()
    assert layer.beta.grad is not None and torch.isfinite(layer.beta.grad)


@pytest.mark.parametrize(
    ("kwargs", "exc"),
    [
        ({"log_scaled": None}, TypeError),
        ({"log_scaled": False, "gain_radius": 0.0}, ValueError),
        ({"log_scaled": False, "gain_bounds": (1.5, 2.0)}, ValueError),
    ],
)
def test_refuses_undeclared_or_invalid_settings(kwargs, exc):
    with pytest.raises(exc):
        WienerGainDataConsistency(**kwargs)


def test_refuses_image_domain_input():
    x, y, mask = _case()
    layer = WienerGainDataConsistency(log_scaled=False)
    with pytest.raises(ValueError, match="k-space only"):
        layer(_stack(x), _stack(y), mask, is_kspace_domain=False)


def test_noise_variance_is_estimated_once_per_measurement(monkeypatch):
    x, y, mask = _case(noise=1.0)
    y_s = _stack(y)
    layer = WienerGainDataConsistency(log_scaled=False)
    calls = []
    real = layer.estimate_noise_variance
    monkeypatch.setattr(layer, "estimate_noise_variance", lambda *a: calls.append(1) or real(*a))
    first = layer(_stack(x * 0.9), y_s, mask, is_kspace_domain=True)
    second = layer(_stack(x * 0.9), y_s, mask, is_kspace_domain=True)
    assert len(calls) == 1
    assert torch.equal(first, second)
    # A new measurement, or the same one modified in place, is estimated afresh.
    layer(_stack(x * 0.9), y_s.clone(), mask, is_kspace_domain=True)
    y_s.mul_(2.0)
    layer(_stack(x * 0.9), y_s, mask, is_kspace_domain=True)
    assert len(calls) == 3


def test_cached_variance_matches_a_fresh_estimate():
    x, y, mask = _case(noise=1.0)
    y_s = _stack(y)
    warm = WienerGainDataConsistency(log_scaled=False)
    warm(_stack(x * 0.5), y_s, mask, is_kspace_domain=True)
    cached = warm(_stack(x * 0.9), y_s, mask, is_kspace_domain=True)
    fresh = WienerGainDataConsistency(log_scaled=False)(
        _stack(x * 0.9), y_s, mask, is_kspace_domain=True
    )
    assert torch.equal(cached, fresh)


def _blurry_prediction_case():
    """A striped phantom, PE lines + ACS, and a Gaussian low-pass of the truth as the prediction."""
    from spectramr.infrastructure.physics.fft_ops import fft2c

    g = torch.Generator().manual_seed(0)
    n, sigma = 64, 0.01
    yy, xx = torch.meshgrid(torch.arange(n) - n / 2, torch.arange(n) - n / 2, indexing="ij")
    r = (yy**2 + xx**2).sqrt()
    img = ((r < 22).float() * (1.0 + 0.5 * ((xx % 4) < 2).float())).to(torch.complex64)
    k = fft2c(img)[None, None]
    y = k + sigma * torch.randn(k.shape, dtype=torch.complex64, generator=g)
    mask = torch.zeros(1, 1, n, n)
    mask[..., ::4] = 1.0
    mask[..., n // 2 - 3 : n // 2 + 3] = 1.0
    return k, y * mask, k * torch.exp(-((r / 6) ** 2)), mask, r, sigma


@pytest.mark.parametrize(
    ("noise_sigma", "min_kept", "max_err"),
    # Estimated sigma^2 reads ~76x the true value on this phantom: its outermost
    # measured bins still carry the stripes' signal (audit F4), hence the looser bound.
    [(0.01, 0.99, 0.01), (None, 0.8, 0.3)],
)
def test_a_blurry_prediction_does_not_overwrite_measured_high_frequencies(noise_sigma, min_kept, max_err):
    """PLANTED: a prediction-power trust kept 0.03 of the measured HF power here (error 0.95); hard DC keeps it all."""
    k, y, pred, mask, r, sigma = _blurry_prediction_case()
    layer = WienerGainDataConsistency(log_scaled=False)
    kw = {} if noise_sigma is None else {"noise_sigma": noise_sigma}
    out = _paired(layer(_stack(pred), _stack(y), mask, is_kspace_domain=True, **kw))[0, 0]
    hf = (mask[0, 0] > 0) & (r > 8) & (k[0, 0].abs() > 10 * sigma)
    kept = out[hf].abs().pow(2).sum() / y[0, 0][hf].abs().pow(2).sum()
    err = (out[hf] - y[0, 0][hf]).abs().norm() / y[0, 0][hf].abs().norm()
    assert kept > min_kept and err < max_err, (float(kept), float(err))


def test_pure_noise_bins_keep_the_prediction():
    """PLANTED: a per-bin max(|y|^2 - sigma^2, 0) estimate kept ~6% of the noise energy at zero prediction."""
    g = torch.Generator().manual_seed(1)
    n, coils = 64, 4
    mask = torch.zeros(1, 1, n, n)
    mask[..., ::4] = 1.0
    mask[..., n // 2 - 3 : n // 2 + 3] = 1.0
    y = torch.randn(4, coils, n, n, dtype=torch.complex64, generator=g) * mask
    layer = WienerGainDataConsistency(log_scaled=False)
    out = _paired(layer(_stack(torch.zeros_like(y)), _stack(y), mask, is_kspace_domain=True, noise_sigma=1.0))
    kept = out.abs().pow(2).sum() / y.abs().pow(2).sum()
    assert kept < 0.02, float(kept)


@pytest.mark.parametrize(("coils", "expected"), [(1, 0.6931), (2, 0.8392), (4, 0.9180), (8, 0.9586)])
def test_median_to_mean_matches_the_gamma_median(coils, expected):
    from spectramr.infrastructure.physics.data_consistency import _median_to_mean

    assert abs(_median_to_mean(coils) - expected) < 2e-3


@pytest.mark.parametrize("coils", [1, 4])
def test_estimated_noise_variance_is_unbiased(coils):
    """The median of a C-coil power average is corrected to sigma^2 before it is subtracted."""
    g = torch.Generator().manual_seed(2)
    n = 128
    mask = torch.zeros(1, 1, n, n)
    mask[..., ::2] = 1.0
    y = 2.0 * torch.randn(1, coils, n, n, dtype=torch.complex64, generator=g) * mask  # sigma^2 = 4
    layer = WienerGainDataConsistency(log_scaled=False)
    y_s = _stack(y)
    sigma2 = layer._trajectory_sigma2(y_s, mask, y, mask)
    assert abs(float(sigma2) / 4.0 - 1.0) < 0.1, float(sigma2)


def test_coil_varying_masks_use_only_the_measuring_coils():
    """A bin one coil measured is not diluted by the zero-filled coils that did not."""
    from spectramr.infrastructure.physics.wiener_signal import local_signal_power

    y = torch.zeros(1, 2, 8, 8, dtype=torch.complex64)
    y[0, 0] = 10.0
    measured = torch.zeros(1, 2, 8, 8, dtype=torch.bool)
    measured[0, 0] = True
    support = measured.any(dim=1, keepdim=True).float()
    s = local_signal_power(y, measured, support, torch.ones(1, 1, 1, 1))
    assert torch.allclose(s[0, 0, 4, 4], torch.tensor(100.0 - (1.0 + 2.0 / 3.0)), atol=1e-4)


def _alpha_after(layer, pred, y, mask):
    # ``y`` may be passed pre-stacked so one measurement tensor spans a trajectory, as in the sampler.
    y_s = y if y.dtype != torch.complex64 else _stack(y)
    layer(_stack(pred), y_s, mask, is_kspace_domain=True, noise_sigma=1e-6)
    return layer._last_gain_stats[0].item()


def test_training_calls_refit_alpha_every_call():
    """Outside a trajectory every call fits its own gain (the training path)."""
    x, y, mask = _case()
    layer = WienerGainDataConsistency(log_scaled=False, learnable_beta=False)
    assert _alpha_after(layer, x / 1.6, y, mask) == pytest.approx(1.6, rel=1e-3)
    assert _alpha_after(layer, x / 1.2, y, mask) == pytest.approx(1.2, rel=1e-3)


def test_a_trajectory_fits_alpha_once_and_reuses_it():
    """PLANTED: per-step refit gave each step's reveals a different gain."""
    x, y, mask = _case()
    layer = WienerGainDataConsistency(log_scaled=False, learnable_beta=False)
    y_s = _stack(y)
    layer.begin_trajectory()
    first = _alpha_after(layer, x / 1.6, y_s, mask)
    later = _alpha_after(layer, x / 1.2, y_s, mask)
    layer.end_trajectory()
    assert first == pytest.approx(1.6, rel=1e-3)
    assert later == pytest.approx(first)
    # A new trajectory (or training after it) fits again.
    assert _alpha_after(layer, x / 1.2, y, mask) == pytest.approx(1.2, rel=1e-3)


def test_a_trajectory_refits_when_the_batch_changes():
    x, y, mask = _case()
    layer = WienerGainDataConsistency(log_scaled=False, learnable_beta=False)
    layer.begin_trajectory()
    _alpha_after(layer, x / 1.6, y, mask)
    alpha = _alpha_after(layer, x[:1] / 1.2, y[:1], mask[:1])
    layer.end_trajectory()
    assert alpha == pytest.approx(1.2, rel=1e-3)


def test_a_different_measurement_inside_a_trajectory_refits():
    """PLANTED: keyed on batch size alone, a same-size new measurement reused a stale gain."""
    x, y, mask = _case()
    layer = WienerGainDataConsistency(log_scaled=False, learnable_beta=False)
    layer.begin_trajectory()
    _alpha_after(layer, x / 1.6, _stack(y), mask)
    alpha = _alpha_after(layer, x / 1.2, _stack(y), mask)  # same shape, new measurement tensor
    layer.end_trajectory()
    assert alpha == pytest.approx(1.2, rel=1e-3)


def test_an_edited_measurement_inside_a_trajectory_refits():
    x, y, mask = _case()
    layer = WienerGainDataConsistency(log_scaled=False, learnable_beta=False)
    y_s = _stack(y)
    layer.begin_trajectory()
    _alpha_after(layer, x / 1.6, y_s, mask)
    y_s.mul_(1.0)  # an in-place write bumps the version
    alpha = _alpha_after(layer, x / 1.2, y_s, mask)
    layer.end_trajectory()
    assert alpha == pytest.approx(1.2, rel=1e-3)


def test_a_changing_mask_keeps_the_trajectory_gain():
    """The additive loop hands a new mask each step; the gain stays the trajectory's."""
    x, y, mask = _case()
    layer = WienerGainDataConsistency(log_scaled=False, learnable_beta=False)
    y_s = _stack(y)
    layer.begin_trajectory()
    first = _alpha_after(layer, x / 1.6, y_s, mask)
    later = _alpha_after(layer, x / 1.2, y_s, mask.clone())
    layer.end_trajectory()
    assert later == pytest.approx(first)


def test_a_nested_trajectory_is_refused():
    """PLANTED: a nested begin dropped the outer trajectory's gain in silence."""
    layer = WienerGainDataConsistency(log_scaled=False, learnable_beta=False)
    layer.begin_trajectory()
    with pytest.raises(RuntimeError, match="inside an open trajectory"):
        layer.begin_trajectory()
    layer.end_trajectory()
    layer.begin_trajectory()  # closed cleanly, a new one opens
    layer.end_trajectory()


def test_gain_telemetry_reports_spread_and_bound_fraction():
    """PLANTED: one sample saturates at the upper bound, one does not."""
    x, y, mask = _case()
    layer = WienerGainDataConsistency(log_scaled=False, learnable_beta=False, gain_bounds=(0.5, 2.0))
    pred = torch.cat([x[:1] / 10.0, x[1:] / 1.5])
    layer(_stack(pred), _stack(y), mask, is_kspace_domain=True, noise_sigma=1e-6)
    mean, lo, hi, frac = layer._last_gain_stats.tolist()
    assert hi == pytest.approx(2.0)
    assert lo == pytest.approx(1.5, rel=1e-3)
    assert mean == pytest.approx(1.75, rel=1e-3)
    assert frac == pytest.approx(0.5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA for sync-debug mode")
def test_the_trajectory_gain_and_telemetry_add_no_host_sync():
    x, y, mask = (t.cuda() for t in _case())
    layer = WienerGainDataConsistency(log_scaled=False, learnable_beta=False).cuda()
    layer.begin_trajectory()
    call = lambda: layer(_stack(x / 1.6), _stack(y), mask, is_kspace_domain=True, noise_sigma=1e-6)  # noqa: E731
    call()
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        call()
    finally:
        torch.cuda.set_sync_debug_mode("default")
        layer.end_trajectory()


def test_the_last_gain_is_kept_per_sample():
    """The reverse integrity check reads alpha per sample; the batch mean is not it."""
    x, y, mask = _case()
    layer = WienerGainDataConsistency(log_scaled=False, learnable_beta=False)
    pred = torch.cat([x[:1] / 1.2, x[1:] / 1.6])
    layer(_stack(pred), _stack(y), mask, is_kspace_domain=True, noise_sigma=1e-6)
    assert layer._last_alpha.shape == (B, 1, 1, 1)
    torch.testing.assert_close(layer._last_alpha.flatten(), torch.tensor([1.2, 1.6]), rtol=1e-3, atol=0)


def _scaled_output(c: float, floor: str, sigma: float | None) -> tuple[torch.Tensor, torch.Tensor]:
    """The layer's output on (c y, c k_hat, c sigma), and c times its output at c = 1."""
    x, y, mask = _case(seed=3, noise=0.5)
    pred = x * 0.8
    noise = None if sigma is None else torch.full((B,), sigma, dtype=torch.float64)

    def run(scale: float) -> torch.Tensor:
        layer = WienerGainDataConsistency(log_scaled=False, learnable_beta=False, floor=floor)
        z = (pred * scale).to(torch.complex128)
        m = (y * scale).to(torch.complex128)
        s = None if noise is None else noise * scale
        return _paired(layer(_stack(z), _stack(m), mask.double(), is_kspace_domain=True, noise_sigma=s))

    return run(c), run(1.0) * c


@pytest.mark.parametrize("c", [1e-6, 1.0, 1e6])
@pytest.mark.parametrize("sigma", [None, 0.5])
def test_relative_floor_scales_the_output_with_the_inputs(c, sigma):
    got, want = _scaled_output(c, "relative", sigma)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5 * float(want.abs().max()))


def test_absolute_floor_breaks_scaling_on_a_small_signal():
    got, want = _scaled_output(1e-6, "absolute", 0.5)
    assert not torch.allclose(got, want, rtol=1e-5, atol=1e-5 * float(want.abs().max()))


def test_an_unknown_floor_raises():
    with pytest.raises(ValueError, match="floor"):
        WienerGainDataConsistency(log_scaled=False, floor="per_sample")


def test_a_missing_measurement_raises_instead_of_returning_the_prediction():
    x, _, mask = _case()
    layer = WienerGainDataConsistency(log_scaled=False)
    with pytest.raises(ValueError, match="needs the measured k-space"):
        layer(_stack(x), None, mask, is_kspace_domain=True)


@pytest.mark.parametrize(("noise_sigma", "reads"), [(None, 1), (0.1, 0)])
def test_the_measured_power_is_computed_only_for_the_noise_estimate(
    noise_sigma, reads, monkeypatch
):
    """The trust weight takes its power from ``local_signal_power``, a declared sigma from none."""
    x, y, mask = _case(noise=0.1)
    layer = WienerGainDataConsistency(log_scaled=False)
    calls = []
    real = layer._measured_power
    monkeypatch.setattr(layer, "_measured_power", lambda k: calls.append(1) or real(k))
    layer(_stack(x), _stack(y), mask, is_kspace_domain=True, noise_sigma=noise_sigma)
    assert len(calls) == reads
