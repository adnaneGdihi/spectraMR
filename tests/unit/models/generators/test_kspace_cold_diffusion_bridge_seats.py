"""Contract I3: the Fourier bridge changes units in one seat and undoes it exactly once.

With ``output_residual: none`` and an identity backbone, ``FourierBridgeNetwork.forward``
must return its own input for every seat the cohort runs: C0's log1p plane, the noise
and noise_log1p units, and the image-token seat (noise units, then ``ifft2c``). A
doubled or a dropped inverse is planted against each.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

import spectramr.models.generators.kspace_cold_diffusion.fourier_bridge.seats as seats_module
from spectramr.models.generators.kspace_cold_diffusion_generator import (
    FourierBridgeNetwork,
    KSpaceColdDiffusionGenerator,
)

#: name -> (generator kwargs, expected seats); C0, N-units, and the image-token seat.
SEATS = {
    "c0_log1p": (
        {"backbone": {"type": "complex_unet"}, "force_pure_kspace": True, "network_log_compress": True},
        ["log1p"],
    ),
    "noise": (
        {
            "backbone": {"type": "complex_unet"},
            "force_pure_kspace": True,
            "network_kspace_units": "noise",
        },
        ["noise"],
    ),
    "noise_log1p": (
        {
            "backbone": {"type": "complex_unet"},
            "force_pure_kspace": True,
            "network_kspace_units": "noise_log1p",
        },
        ["noise_log1p"],
    ),
    "image_tokens": (
        {"backbone": {"type": "unet"}, "force_pure_kspace": False, "network_kspace_units": "noise"},
        ["noise", "image_ifft"],
    ),
}


class _Identity(nn.Module):
    """Returns the leading ``channels`` of its input: the bridge's own inverse must close it."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels

    def forward(self, x: torch.Tensor, **_: object) -> torch.Tensor:
        return x[:, : self.channels]


def _bridge(seat: str) -> FourierBridgeNetwork:
    kwargs, _ = SEATS[seat]
    model = KSpaceColdDiffusionGenerator(
        in_channels=8,
        out_channels=8,
        condition_with_smaps=False,
        base_channels=8,
        num_layers=2,
        attention_type="none",
        dc_method="hard",
        dc_noise_sigma_source="committed",
        kspace_log_scaled=False,
        output_residual="none",
        **kwargs,
    ).eval()
    bridge = model.backbone
    assert isinstance(bridge, FourierBridgeNetwork)
    bridge.backbone = _Identity(bridge.config.out_channels)
    return bridge


def _round_trip(bridge: FourierBridgeNetwork) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    x = torch.randn(2, bridge.config.in_channels, 16, 16) * 3.0
    sigma = torch.tensor([0.05, 0.2])
    with torch.no_grad():
        out = bridge(x, measurement_noise_sigma=sigma)
    return out, x[:, : out.shape[1]]


@pytest.mark.parametrize("seat", sorted(SEATS))
def test_the_bridge_round_trip_is_exact_before_dc(seat: str) -> None:
    out, expected = _round_trip(_bridge(seat))
    torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("seat", sorted(SEATS))
def test_the_record_names_the_seats_forward_opens(seat: str, monkeypatch) -> None:
    """The applied record is the forward's own seat stack, not a re-derivation from kwargs."""
    bridge = _bridge(seat)
    opened: list[str] = []
    real_open = FourierBridgeNetwork._open_seat

    def spy(seats: list[str], name: str, value: torch.Tensor) -> torch.Tensor:
        opened.append(name)
        return real_open(seats, name, value)

    monkeypatch.setattr(FourierBridgeNetwork, "_open_seat", staticmethod(spy))
    _round_trip(bridge)
    assert opened == SEATS[seat][1] == bridge.applied_record()["seats"]


def test_the_generator_record_carries_units_domain_norm_and_residual() -> None:
    model = KSpaceColdDiffusionGenerator(
        in_channels=8,
        out_channels=8,
        condition_with_smaps=False,
        base_channels=8,
        num_layers=2,
        attention_type="none",
        dc_method="hard",
        kspace_log_scaled=False,
        backbone={"type": "complex_unet"},
        force_pure_kspace=True,
        network_log_compress=True,
        kspace_feature_norm="rms",
        output_residual="input",
    )
    assert model.applied_record() == {
        "bridge": "fourier",
        "seats": ["log1p"],
        "network_kspace_units": "none",
        "network_log_compress": True,
        "network_log_scale": "unmatched",
        "loader_log1p": False,
        "network_domain": "kspace",
        "feature_norm": "rms",
        "output_residual": "input@log1p",
    }


# --- planted violations -------------------------------------------------------------


@pytest.mark.parametrize("seat", ["noise", "noise_log1p", "image_tokens"])
def test_planted_double_units_decode_breaks_the_round_trip(seat: str, monkeypatch) -> None:
    real = seats_module.decode_units
    monkeypatch.setattr(seats_module, "decode_units", lambda z, s, u: real(real(z, s, u), s, u))
    out, expected = _round_trip(_bridge(seat))
    assert not torch.allclose(out, expected, atol=1e-3)


@pytest.mark.parametrize("seat", ["noise", "noise_log1p", "image_tokens"])
def test_planted_missing_units_decode_breaks_the_round_trip(seat: str, monkeypatch) -> None:
    monkeypatch.setattr(seats_module, "decode_units", lambda z, s, u: z)
    out, expected = _round_trip(_bridge(seat))
    assert not torch.allclose(out, expected, atol=1e-3)


def test_planted_dropped_expm1_breaks_the_c0_round_trip(monkeypatch) -> None:
    monkeypatch.setattr(seats_module, "decompress_kspace_log", lambda z, *a, **k: z)
    out, expected = _round_trip(_bridge("c0_log1p"))
    assert not torch.allclose(out, expected, atol=1e-3)


def test_planted_double_expm1_breaks_the_c0_round_trip(monkeypatch) -> None:
    real = seats_module.decompress_kspace_log
    monkeypatch.setattr(seats_module, "decompress_kspace_log", lambda z, *a, **k: real(real(z)))
    out, expected = _round_trip(_bridge("c0_log1p"))
    assert not torch.allclose(out, expected, atol=1e-3)


def test_the_smaps_conditioned_c0_bridge_runs_a_forward() -> None:
    """C0 conditions on SENSE-map spectra (16 input channels): only the measured coils are
    log-compressed, which leaves a strided stack at the channel interleave. A ``.view`` there
    failed at training step 1 on every k-space-seat arm; the interleave must reshape."""
    model = KSpaceColdDiffusionGenerator(
        in_channels=8,
        out_channels=8,
        condition_with_smaps=True,
        base_channels=8,
        num_layers=2,
        attention_type="none",
        dc_method="hard",
        dc_noise_sigma_source="committed",
        kspace_log_scaled=False,
        output_residual="none",
        **SEATS["c0_log1p"][0],
    ).eval()
    bridge = model.backbone
    assert bridge.config.in_channels == 16
    bridge.backbone = _Identity(bridge.config.out_channels)
    with torch.no_grad():
        out = bridge(torch.randn(2, 16, 32, 32), measurement_noise_sigma=torch.full((2,), 0.1))
    assert out.shape[0] == 2 and torch.isfinite(out).all()
