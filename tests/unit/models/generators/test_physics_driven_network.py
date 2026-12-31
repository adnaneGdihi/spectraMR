"""``physics_driven``: a solver layer as the data-consistency step of every cascade, or none."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.fft_ops import sense_adjoint, sense_forward
from spectramr.infrastructure.physics.integration import OperatorProjectionDataConsistency
from spectramr.infrastructure.physics.solver_layer import MuSpec, solver_layer
from spectramr.models.generators.physics_driven_network import UnrolledPhysicsNetwork

B, C, H, W = 2, 4, 32, 32


def _batch() -> dict[str, torch.Tensor]:
    """A smooth complex object behind four coils, a third of its columns sampled."""
    torch.manual_seed(0)
    y, x = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    shift = torch.tensor([0.0, 0.3]).view(B, 1, 1)
    truth = torch.exp(-3 * ((x - shift) ** 2 + y**2)) * torch.exp(1j * (x + shift))
    phase = torch.arange(C) * torch.pi / 2
    maps = torch.stack([torch.exp(-((x - p.cos()) ** 2 + (y - p.sin()) ** 2)) + 0j for p in phase])
    maps = (maps / maps.abs().square().sum(0).sqrt()).expand(B, C, H, W).contiguous()
    keep = torch.zeros(W)
    keep[::3] = 1
    keep[W // 2 - 2 : W // 2 + 2] = 1
    mask = keep.expand(B, 1, H, W).contiguous()
    kspace = sense_forward(truth[:, None], maps, mask)
    kspace = (kspace + 0.02 * torch.randn_like(kspace)) * mask
    start = sense_adjoint(kspace, maps, mask)[:, 0]
    return {
        "x": torch.view_as_real(start).movedim(-1, 1).contiguous(),
        "kspace_measured": kspace,
        "mask": mask,
        "sensitivity_maps": maps,
        "truth": torch.view_as_real(truth).movedim(-1, 1).contiguous(),
    }


def _network(layer: torch.nn.Module | None) -> UnrolledPhysicsNetwork:
    torch.manual_seed(1)
    return UnrolledPhysicsNetwork(num_cascades=2, hidden_channels=8, data_consistency=layer)


def test_without_the_argument_the_network_is_the_old_one() -> None:
    model = _network(None)
    assert isinstance(model.dc_layer, OperatorProjectionDataConsistency)
    assert all(k.startswith("denoiser.") for k in model.state_dict())


def test_the_layer_is_the_step_of_every_cascade() -> None:
    batch = _batch()
    batch.pop("truth")
    layer = solver_layer("cg_sense", mu=MuSpec(0.05, learnable=True))
    calls: list[tuple[int, ...]] = []
    layer.register_forward_hook(lambda _m, _a, out: calls.append(tuple(out.shape)))
    model = _network(layer)
    assert model(**batch).shape == (B, 2, H, W)
    assert calls == [(B, H, W)] * 2
    assert set(model.state_dict()) - set(_network(None).state_dict()) == {"data_consistency.log_mu"}


def test_the_layer_without_a_measurement_is_refused() -> None:
    model = _network(solver_layer("cg_sense"))
    with pytest.raises(ValueError, match="no k-space"):
        model(_batch()["x"], mask=_batch()["mask"])


def test_the_network_and_mu_train() -> None:
    """The overfit. ``mu`` starts at 1, which trusts the untrained network's image as much as the
    data, so it has to fall while the loss does."""
    batch = _batch()
    truth = batch.pop("truth")
    layer = solver_layer("cg_sense", params={"max_iter": 20}, mu=MuSpec(1.0, learnable=True))
    model = _network(layer)
    optimizer = torch.optim.Adam(
        [
            {"params": model.denoiser.parameters(), "lr": 3e-3},
            {"params": layer.parameters(), "lr": 5e-2},
        ]
    )
    losses, mus = [], []
    for _ in range(20):
        optimizer.zero_grad(set_to_none=True)
        loss = (model(**batch) - truth).square().mean()
        loss.backward()
        assert all(p.grad is not None for p in model.parameters())
        optimizer.step()
        losses.append(loss.item())
        mus.append(layer.log_mu.exp().item())  # ty: ignore[missing-union-attribute]
    assert losses[-1] < 0.2 * losses[0]
    assert mus[-1] < 0.8
