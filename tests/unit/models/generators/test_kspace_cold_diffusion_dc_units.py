"""Contract I4: data consistency acts on linear k-space in the measurement's basis and units.

An identity backbone makes the bridge output the input k-space, so with ``x == y`` the
prediction DC receives must equal ``y`` on every measured bin, for each seat and each of
the cohort's DC layers. A seat whose inverse never runs (planted by deleting the call
from the bridge's source) must raise before DC, not hand it a log1p or noise-unit plane.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from spectramr.models.generators.kspace_cold_diffusion.fourier_bridge import (
    forward_finish,
    forward_prepare,
)
from spectramr.models.generators.kspace_cold_diffusion_generator import (
    FourierBridgeNetwork,
    KSpaceColdDiffusionGenerator,
)

#: Seats under test: C0's log1p plane, the noise_log1p units, and the image-token seat.
SEATS = {
    "c0_log1p": {
        "backbone": {"type": "complex_unet"},
        "force_pure_kspace": True,
        "network_log_compress": True,
    },
    "noise_log1p": {
        "backbone": {"type": "complex_unet"},
        "force_pure_kspace": True,
        "network_kspace_units": "noise_log1p",
    },
    "image_tokens": {
        "backbone": {"type": "unet"},
        "force_pure_kspace": False,
        "network_kspace_units": "noise",
    },
}
#: dc_method -> extra generator kwargs; the guard clamps in the committed coil basis.
DC = {
    "whitened_guard": {"dc_guard_radius": 3.0},
    "hard": {},
    "wiener_gain": {"dc_weight": 0.5},
}


class _Identity(nn.Module):
    """Leading ``channels`` of the input; keeps the replaced backbone's geometry gain seat."""

    def __init__(self, channels: int, geometry_gain: nn.Module | None) -> None:
        super().__init__()
        self.channels = channels
        self.geometry_gain = geometry_gain

    def forward(self, x: torch.Tensor, **_: object) -> torch.Tensor:
        return x[:, : self.channels]


def _spy_on_dc(model: KSpaceColdDiffusionGenerator) -> list[tuple[torch.Tensor, ...]]:
    """What the DC layer was handed; a hook, so the layer keeps its own type."""
    seen: list[tuple[torch.Tensor, ...]] = []
    model.dc_layer.register_forward_pre_hook(
        lambda _m, args: seen.append(tuple(a.detach().clone() for a in args[:3]))
    )
    return seen


def _generator(seat: str, dc_method: str) -> KSpaceColdDiffusionGenerator:
    model = KSpaceColdDiffusionGenerator(
        in_channels=8,
        out_channels=8,
        condition_with_smaps=False,
        base_channels=8,
        num_layers=2,
        attention_type="none",
        dc_method=dc_method,
        dc_noise_sigma_source="committed",
        kspace_log_scaled=False,
        output_residual="none",
        **SEATS[seat],
        **DC[dc_method],
    ).eval()
    bridge = model.backbone
    bridge.backbone = _Identity(
        bridge.config.out_channels, getattr(bridge.backbone, "geometry_gain", None)
    )
    model.dc_seen = _spy_on_dc(model)
    return model


def _forward(model: KSpaceColdDiffusionGenerator) -> torch.Tensor:
    torch.manual_seed(0)
    y = torch.randn(2, 8, 16, 16) * 3.0
    mask = torch.zeros(2, 1, 16, 16)
    mask[..., ::2] = 1.0
    y = y * mask
    with torch.no_grad():
        return model(
            y,
            timesteps=torch.zeros(2, dtype=torch.long),
            kspace_measured=y,
            mask=mask,
            measurement_noise_sigma=torch.tensor([0.05, 0.2]),
        )


@pytest.mark.parametrize("dc_method", sorted(DC))
@pytest.mark.parametrize("seat", sorted(SEATS))
def test_dc_receives_linear_kspace_in_the_measurement_basis(seat: str, dc_method: str) -> None:
    model = _generator(seat, dc_method)
    _forward(model)
    ((pred, measured, mask),) = model.dc_seen
    measured_bins = mask.expand_as(pred).bool()
    # A log1p, noise-unit or image plane would differ from y; linear, same-basis k-space does not.
    torch.testing.assert_close(pred[measured_bins], measured[measured_bins], atol=1e-4, rtol=1e-4)


def _planted_bridge(old: str, new: str) -> type[FourierBridgeNetwork]:
    """A bridge whose ``forward_finish`` stage is re-executed from its source with ``old`` replaced."""
    source = inspect.getsource(forward_finish.finish_forward)
    assert source.count(old) == 1, old
    namespace = dict(vars(forward_finish))
    exec(compile(source.replace(old, new), forward_finish.__file__, "exec"), namespace)
    finish = SimpleNamespace(finish_forward=namespace["finish_forward"])
    drive = {**vars(forward_prepare), "forward_finish": finish}
    exec(compile(inspect.getsource(forward_prepare.forward), forward_prepare.__file__, "exec"), drive)
    # A subclass, so the generator's isinstance checks still see a bridge.
    return type("FourierBridgeNetwork", (FourierBridgeNetwork,), {"forward": drive["forward"]})


#: seat -> (the close loop in the bridge source, the same loop skipping that seat's inverse).
_CLOSE_LOOP = "for seat in reversed(self.seat_plan):"
SKIPPED_INVERSE = {
    name: (_CLOSE_LOOP, f"for seat in [s for s in reversed(self.seat_plan) if s != {seat!r}]:")
    for name, seat in (
        ("c0_log1p", "log1p"),
        ("noise_log1p", "noise_log1p"),
        ("image_tokens", "image_ifft"),
    )
}


@pytest.mark.parametrize("dc_method", sorted(DC))
@pytest.mark.parametrize("seat", sorted(SKIPPED_INVERSE))
def test_planted_skipped_inverse_is_refused_before_dc(seat: str, dc_method: str) -> None:
    model = _generator(seat, dc_method)
    model.backbone.__class__ = _planted_bridge(*SKIPPED_INVERSE[seat])
    with pytest.raises(RuntimeError, match=r"never undone|ran with open seats"):
        _forward(model)
    assert model.dc_seen == []


def test_planted_doubled_inverse_is_refused() -> None:
    old = "seats, seat, self._undo_seat(seat, kspace_prediction, units_sigma)"
    double = (
        "seats, seat, self._close_seat(seats, seat, "
        "self._undo_seat(seat, kspace_prediction, units_sigma))"
    )
    model = _generator("c0_log1p", "hard")
    model.backbone.__class__ = _planted_bridge(old, double)
    with pytest.raises(RuntimeError, match="ran with open seats"):
        _forward(model)
