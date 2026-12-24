"""The guard and Wiener invariants of ``reverse_integrity_check``.

One planted violation per invariant, a valid output that passes, and every reverse
loop run with each layer and the check on, which must not trip.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.whitened_guard_dc import WhitenedGuardDataConsistency
from spectramr.infrastructure.physics.wiener_gain_dc import WienerGainDataConsistency
from spectramr.models.diffusion.kspace_process import (
    VALID_REVERSE_MODES,
    KSpaceUndersamplingProcess,
    PhysicsInformedColdDiffusion,
)
from spectramr.models.diffusion.reverse_integrity import ReverseIntegrityError
from spectramr.models.diffusion.reverse_integrity_dc import (
    verify_whitened_guard,
    verify_wiener_gain,
)
from spectramr.models.diffusion.reverse_physics_constants import HARD_PINNED_REVERSE_MODE

pytestmark = pytest.mark.unit

B, C, H, W = 2, 4, 32, 32


def _stack(z: torch.Tensor) -> torch.Tensor:
    return torch.stack([z.real, z.imag], dim=2).flatten(1, 2)


def _paired(x: torch.Tensor) -> torch.Tensor:
    return torch.complex(x[:, 0::2], x[:, 1::2])


def _case(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    y = 100.0 * torch.randn(B, C, H, W, dtype=torch.complex64, generator=g)
    mask = torch.zeros(B, 1, H, W)
    mask[..., ::2] = 1.0
    mask[..., W // 2 - 3 : W // 2 + 3] = 1.0
    pred = y + 20.0 * torch.randn(B, C, H, W, dtype=torch.complex64, generator=g)
    return _stack(pred), _stack(y * mask), mask


def _guard_case(noise_basis: str):
    pred, meas, mask = _case()
    layer = WhitenedGuardDataConsistency(
        guard_radius=3.0, log_scaled=False, noise_basis=noise_basis
    )
    sigma = torch.tensor([1.0, 2.0])
    out = layer(pred, meas, mask, is_kspace_domain=True, noise_sigma=sigma)
    return layer, out, meas, mask, 3.0 * sigma.view(-1, 1, 1, 1)


def _raises(invariant: str, fn, *args, **kwargs) -> None:
    with pytest.raises(ReverseIntegrityError) as info:
        fn(*args, **kwargs)
    assert info.value.invariant == invariant


@pytest.mark.parametrize("basis", ["committed", "identity"])
def test_a_guard_output_passes(basis) -> None:
    layer, out, meas, mask, radius = _guard_case(basis)
    assert float(layer._last_bind_fraction) > 0.5  # the clamp actually bound
    verify_whitened_guard(out, meas, mask, layer.whiten, radius, where="t")


@pytest.mark.parametrize("basis", ["committed", "identity"])
def test_a_measured_bin_pushed_beyond_the_guard_trips(basis) -> None:
    """PLANTED: one measured channel-bin moved past c * sigma_s."""
    layer, out, meas, mask, radius = _guard_case(basis)
    out = out.clone()
    out[1, 0, 5, W // 2] += 3.0 * float(radius[1])  # column W/2 is measured
    _raises(
        "whitened_guard", verify_whitened_guard, out, meas, mask, layer.whiten, radius, where="t"
    )


def test_an_unmeasured_bin_far_from_y_does_not_trip_the_guard() -> None:
    layer, out, meas, mask, radius = _guard_case("committed")
    out = out.clone()
    out[0, 0, 5, 1] += 1e4  # column 1 is unmeasured
    verify_whitened_guard(out, meas, mask, layer.whiten, radius, where="t")


def _wiener_case(log_scaled: bool):
    pred, meas, mask = _case()
    if log_scaled:
        from spectramr.data.normalization.kspace_log import compress_kspace_log

        pred, meas = (
            compress_kspace_log(pred / 100, channel_dim=1),
            compress_kspace_log(meas / 100, channel_dim=1),
        )
    layer = WienerGainDataConsistency(log_scaled=log_scaled, learnable_beta=False)
    out = layer(pred * 0.7, meas, mask, is_kspace_domain=True)
    return layer, out, pred * 0.7, mask


@pytest.mark.parametrize("log_scaled", [False, True])
def test_a_wiener_output_passes(log_scaled) -> None:
    layer, out, pred, mask = _wiener_case(log_scaled)
    assert layer._last_alpha.shape == (B, 1, 1, 1)
    verify_wiener_gain(out, pred, mask, layer._last_alpha, log_scaled=log_scaled, where="t")


@pytest.mark.parametrize("log_scaled", [False, True])
def test_a_perturbed_unmeasured_wiener_bin_trips(log_scaled) -> None:
    """PLANTED: one unmeasured bin is no longer alpha * k_hat."""
    layer, out, pred, mask = _wiener_case(log_scaled)
    out = out.clone()
    out[1, 2, 7, 1] *= 1.01  # column 1 is unmeasured
    _raises(
        "wiener_gain",
        verify_wiener_gain,
        out,
        pred,
        mask,
        layer._last_alpha,
        log_scaled=log_scaled,
        where="t",
    )


def test_a_wiener_output_checked_against_the_wrong_gain_trips() -> None:
    """PLANTED: the sample-mean gain is not the per-sample one."""
    pred, meas, mask = _case()
    pred = pred * torch.tensor([0.7, 1.2]).view(-1, 1, 1, 1)
    layer = WienerGainDataConsistency(log_scaled=False, learnable_beta=False)
    out = layer(pred, meas, mask, is_kspace_domain=True)
    mean = layer._last_alpha.mean().expand(B, 1, 1, 1)
    _raises("wiener_gain", verify_wiener_gain, out, pred, mask, mean, log_scaled=False, where="t")


# ---------------------------------------------------------------------------
# The loops, with the real layers and the check on.
# ---------------------------------------------------------------------------


class _Model(torch.nn.Module):
    def __init__(self, target: torch.Tensor, dc_layer: torch.nn.Module, gain: float) -> None:
        super().__init__()
        self.target, self.gain, self.dc_layer = target, gain, dc_layer
        self.kspace_process = KSpaceUndersamplingProcess(
            num_timesteps=8,
            base_acceleration=1.0,
            max_acceleration=4.0,
            center_fraction=0.08,
            train_identity_rung=True,
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, **_kw: object) -> torch.Tensor:
        return self.target * self.gain


def _loop(mode: str, dc: str, layer: torch.nn.Module, gain: float = 1.3):
    torch.manual_seed(0)
    target = 100.0 * torch.randn(B, 2 * C, H, W)
    model = _Model(target, layer, gain)
    mask = model.kspace_process.mask_at(7, (H, W)).reshape(1, 1, H, W).float()
    sampler = PhysicsInformedColdDiffusion(
        model=model,
        num_timesteps=8,
        max_acceleration=4.0,
        center_fraction=0.08,
        dc_method=dc,
        reverse_mode=mode,
        reverse_clip_ratio=4.0,
        refine_alpha=0.5 if mode == "reveal_refine_dc" else None,
        support_radius=2 if mode == "support_ordered_dc" else None,
        kspace_log_scaled=False,
        integrity_check="raise",
        measurement_noise_sigma=torch.tensor([1.0, 2.0]),
    )
    return sampler, target * mask, mask


@pytest.mark.parametrize("mode", sorted(VALID_REVERSE_MODES - {HARD_PINNED_REVERSE_MODE}))
@pytest.mark.parametrize("dc", ["whitened_guard", "wiener_gain"])
def test_every_loop_runs_clean_with_the_noise_level_layers(mode, dc) -> None:
    layer = (
        WhitenedGuardDataConsistency(guard_radius=3.0, log_scaled=False)
        if dc == "whitened_guard"
        else WienerGainDataConsistency(log_scaled=False, learnable_beta=False)
    )
    sampler, meas, mask = _loop(mode, dc, layer.eval())
    with torch.no_grad():
        sampler.sample(meas, mask, start_timestep=7)
    assert sampler.reverse_stats["integrity_steps_verified"] > 0


_MODES = sorted(VALID_REVERSE_MODES - {HARD_PINNED_REVERSE_MODE})


@pytest.mark.parametrize("mode", _MODES)
def test_a_guard_that_lets_a_measured_bin_through_is_stopped(monkeypatch, mode) -> None:
    """PLANTED: a guard layer that returns the prediction unclamped."""
    layer = WhitenedGuardDataConsistency(guard_radius=3.0, log_scaled=False)
    monkeypatch.setattr(layer, "forward", lambda x, *a, **k: x)
    sampler, meas, mask = _loop(mode, "whitened_guard", layer)
    with pytest.raises(ReverseIntegrityError) as info, torch.no_grad():
        sampler.sample(meas, mask, start_timestep=7)
    assert info.value.invariant == "whitened_guard"


@pytest.mark.parametrize("mode", _MODES)
def test_a_wiener_layer_that_rewrites_unmeasured_bins_is_stopped(monkeypatch, mode) -> None:
    """PLANTED: the Wiener output is shifted off the support after the gain."""
    layer = WienerGainDataConsistency(log_scaled=False, learnable_beta=False)
    real = layer.forward
    monkeypatch.setattr(layer, "forward", lambda x, y, m, **k: real(x, y, m, **k) + (1 - m))
    sampler, meas, mask = _loop(mode, "wiener_gain", layer)
    with pytest.raises(ReverseIntegrityError) as info, torch.no_grad():
        sampler.sample(meas, mask, start_timestep=7)
    assert info.value.invariant == "wiener_gain"
