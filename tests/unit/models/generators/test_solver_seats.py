"""``SeatedGenerator`` on a batch of slices: which seat runs, on what, and what the network sees."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from spectramr.data.volume_types import channel_stacked_to_complex, complex_to_channel_stacked
from spectramr.infrastructure.physics.fft_ops import fft2c

pytest.importorskip("spectramr_io.solvers", reason="solves NOT TESTED: no solvers")

from spectramr.models.generators.classical_recon import ClassicalRecon
from spectramr.models.generators.solver_seats import SeatedGenerator

N, C = 32, 4


class _Net(nn.Module):
    """Keeps what it is handed; its one weight starts at the identity."""

    def __init__(self) -> None:
        super().__init__()
        self.gain = nn.Parameter(torch.ones(()))
        self.seen: dict = {}

    def auxiliary_loss_keys(self) -> tuple[str, ...]:
        return ("aux",)

    def forward(self, x, kspace_measured=None, mask=None, sensitivity_maps=None):
        self.seen = {"x": x, "kspace": kspace_measured, "mask": mask, "maps": sensitivity_maps}
        return self.gain * x


def brain(symmetric: bool = False) -> tuple[torch.Tensor, ...]:
    """``(image [B, H, W], maps, k-space, mask)`` of two slices, every second line and a centre."""
    y, x = torch.meshgrid(torch.linspace(-1, 1, N), torch.linspace(-1, 1, N), indexing="ij")
    angle = 2 * torch.pi * torch.arange(C) / C
    near = (y - angle.sin()[:, None, None]) ** 2 + (x - angle.cos()[:, None, None]) ** 2
    maps = torch.polar(torch.exp(-near), x * angle[:, None, None])
    maps = (maps / maps.abs().square().sum(0).sqrt()).to(torch.complex64)
    inside = (y**2 + x**2 < 0.6).float()
    image = torch.stack([inside * (1 + 0.5 * x), inside * (1 - 0.5 * y)]).to(torch.complex64)
    maps = maps.expand(2, C, N, N).contiguous()
    mask = torch.zeros(N)
    mask[::2] = mask[N // 2 - 6 : N // 2 + 7] = 1
    if symmetric:  # about the k-space centre N // 2
        mask[1:] = torch.maximum(mask[1:], mask[1:].flip(0))
        mask[0] = 0
    mask = mask.expand(2, 1, N, N).contiguous()
    return image, maps, fft2c(maps * image[:, None]), mask


def seat(method: str, out: int = 2, **params) -> ClassicalRecon:
    return ClassicalRecon(2 * C, out, method=method, solver_params=params)


def seated(reads: str = "image", **seats) -> SeatedGenerator:
    return SeatedGenerator(_Net(), seats, reads=reads, in_channels=2)


def _error(got: torch.Tensor, image: torch.Tensor) -> float:
    got = channel_stacked_to_complex(got)[:, 0]
    return float((got - image).norm() / image.norm())


def test_the_initial_reconstruction_reaches_the_network_and_beats_the_adjoint() -> None:
    image, maps, kspace, mask = brain()
    x = complex_to_channel_stacked(kspace * mask)
    alone, solved = seated(), seated(initial_recon=seat("cg_sense", mu=1e-3, max_iter=40))
    errors = [_error(m(x, mask=mask, sensitivity_maps=maps), image) for m in (alone, solved)]
    assert errors[1] < 0.5 * errors[0]
    torch.testing.assert_close(solved.network.seen["kspace"], kspace * mask)  # ty: ignore[invalid-argument-type, not-subscriptable]


def test_training_and_evaluation_run_the_same_seats() -> None:
    _, maps, kspace, mask = brain()
    model = seated(initial_recon=seat("cg_sense"))
    x = complex_to_channel_stacked(kspace * mask)
    trained = model.train()(x, mask=mask, sensitivity_maps=maps)
    assert torch.equal(trained, model.eval()(x, mask=mask, sensitivity_maps=maps))
    trained.sum().backward()
    assert model.network.gain.grad is not None


def test_a_fill_never_becomes_the_measurement() -> None:
    image, maps, kspace, mask = brain()
    model = seated(kspace_fill=seat("grappa", out=2 * C))
    got = model(complex_to_channel_stacked(kspace * mask), mask=mask, sensitivity_maps=maps)
    alone = seated()(complex_to_channel_stacked(kspace * mask), mask=mask, sensitivity_maps=maps)
    assert _error(got, image) < 0.5 * _error(alone, image)
    seen = model.network.seen
    torch.testing.assert_close(seen["kspace"], kspace * mask)  # ty: ignore[invalid-argument-type, not-subscriptable]
    assert torch.equal(seen["mask"], mask)  # ty: ignore[invalid-argument-type, not-subscriptable]


def test_found_maps_are_the_ones_later_seats_and_the_network_use(monkeypatch) -> None:
    _, maps, kspace, mask = brain()
    model = seated(coil_maps=seat("nlinv", out=2 * C), initial_recon=seat("cg_sense"))
    used = {}
    solve = model.seats["initial_recon"].plane_outputs

    def spy(k, m, given, arrays):
        used["maps"] = given
        return solve(k, m, given, arrays)  # ty: ignore[not-callable]

    monkeypatch.setattr(model.seats["initial_recon"], "plane_outputs", spy)
    model(complex_to_channel_stacked(kspace * mask), mask=mask, sensitivity_maps=maps)
    assert not torch.allclose(used["maps"], maps)
    assert used["maps"] is model.network.seen["maps"]  # ty: ignore[invalid-argument-type, not-subscriptable]


def test_virtual_coils_travel_with_their_kspace_and_the_measurement_stays() -> None:
    _, maps, kspace, mask = brain(symmetric=True)
    model = seated(
        coil_maps=seat("vcc_maps", out=2 * C, smooth_phase=True), initial_recon=seat("cg_sense")
    )
    seen = {}
    solve = model.seats["initial_recon"].plane_outputs
    model.seats["initial_recon"].plane_outputs = lambda k, m, s, a: (  # ty: ignore[invalid-assignment]
        seen.update(k=k, m=m, s=s) or solve(k, m, s, a)  # ty: ignore[not-callable]
    )
    model(complex_to_channel_stacked(kspace * mask), mask=mask, sensitivity_maps=maps)
    assert seen["k"].shape[1] == seen["s"].shape[1] == 2 * C
    assert torch.equal(seen["m"], mask)
    assert model.network.seen["kspace"].shape[1] == model.network.seen["maps"].shape[1] == C  # ty: ignore[invalid-argument-type, not-subscriptable]


def test_the_seats_hold_no_weights_and_the_networks_hooks_stay_reachable() -> None:
    model = seated(initial_recon=seat("cg_sense"))
    assert set(model.state_dict()) == {"network.gain"}
    assert model.auxiliary_loss_keys() == ("aux",)
    assert not hasattr(model, "forward_with_intermediates")
    assert model.solver_record["seats"]["initial_recon"]["solver"] == "cg_sense"


def test_planted_batches_are_refused() -> None:
    _, maps, kspace, mask = brain()
    x, model = complex_to_channel_stacked(kspace * mask), seated(initial_recon=seat("cg_sense"))
    with pytest.raises(ValueError, match="no sampling mask"):
        model(x, sensitivity_maps=maps)
    with pytest.raises(ValueError, match="maps of 3"):
        model(x, mask=mask, sensitivity_maps=maps[:, :3])
    with pytest.raises(ValueError, match="no coil maps"):
        seated()(x, mask=mask)
    with pytest.raises(ValueError, match="off the grid"):
        model(x, mask=mask, sensitivity_maps=maps, k_trajectory=torch.zeros(2, 2, 5))


def test_each_seat_reports_its_own_solves() -> None:
    _, maps, kspace, mask = brain()
    model = seated(initial_recon=seat("cg_sense")).eval()
    model.clear_solve_report()
    model(complex_to_channel_stacked(kspace * mask), mask=mask, sensitivity_maps=maps)
    assert all(name.startswith("val_solver_initial_recon_") for name in model.take_solve_report())
