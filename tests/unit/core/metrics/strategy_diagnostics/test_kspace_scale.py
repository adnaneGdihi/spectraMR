"""Each value equals the inline formula of the diffusion diagnostics."""

import torch

from spectramr.core.metrics.registry import shared_metric

CPU = torch.device("cpu")


def test_unmeasured_change_ratio_with_and_without_the_acquired_plane() -> None:
    g = torch.Generator().manual_seed(0)
    pred, x_t, target = (torch.randn(2, 4, 8, 8, generator=g) for _ in range(3))
    mask = (torch.rand(2, 1, 8, 8, generator=g) > 0.5).float()
    acquired = (torch.rand(2, 1, 8, 8, generator=g) > 0.2).float()
    metric = shared_metric("unmeasured_bin_change_ratio", CPU)
    for plane in (None, acquired):
        region = 1.0 - mask if plane is None else (1.0 - mask) * plane
        old = torch.linalg.vector_norm((pred - x_t) * region) / torch.linalg.vector_norm(
            target * region
        )
        assert torch.equal(metric(pred, target, x_t=x_t, mask=mask, acquired=plane), old)
    assert float(metric(x_t, target, x_t=x_t, mask=mask)) == 0.0


def test_energy_ratio_and_gain_of_a_halved_prediction() -> None:
    g = torch.Generator().manual_seed(1)
    target = torch.rand(2, 1, 8, 8, generator=g)
    pred = target * 0.5
    energy = shared_metric("magnitude_energy_ratio", CPU)(pred, target, eps=1e-12)
    old_energy = pred.pow(2).sum().float() / target.pow(2).sum().float().clamp(min=1e-12)
    assert torch.equal(energy, old_energy)
    gain = shared_metric("least_squares_gain", CPU)(pred, target, eps=1e-12)
    old_gain = (pred * target).sum().float() / pred.pow(2).sum().float().clamp(min=1e-12)
    assert torch.equal(gain, old_gain)
    torch.testing.assert_close(gain, torch.tensor(2.0))
    silent = torch.zeros_like(target)
    assert float(shared_metric("least_squares_gain", CPU)(silent, target)) == 0.0
