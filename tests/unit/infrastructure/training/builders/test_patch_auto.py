"""patch_size: auto from a measured step and the scaled memory budget."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.core.memory_budget import MemoryBudgetError
from spectramr.infrastructure.training.builders import patch_auto
from spectramr.infrastructure.training.builders.patch_auto import (
    auto_patch_resolver,
    candidate_sizes,
    patch_budget_bytes,
)


def _config(margin=0.1, batch=2, channels=2):
    return SimpleNamespace(
        optimization=SimpleNamespace(memory=SimpleNamespace(safety_margin=margin)),
        data=SimpleNamespace(loader=SimpleNamespace(batch_size=batch)),
        model=SimpleNamespace(in_channels=channels),
    )


CUDA = torch.device("cuda", 0)


def test_candidates_are_multiples_of_16_up_to_the_slice_and_the_slice() -> None:
    assert candidate_sizes((40, 64)) == [16, 32, 48, 64]
    assert candidate_sizes((204, 204))[-2:] == [192, 204]


def test_the_budget_is_scaled_down_by_the_margin(monkeypatch) -> None:
    monkeypatch.setattr(patch_auto, "memory_budget_bytes", lambda device: 1000)
    assert patch_budget_bytes(CUDA, 0.25) == 750


def test_a_configured_peak_budget_caps_the_patch_budget(monkeypatch) -> None:
    monkeypatch.setattr(patch_auto, "memory_budget_bytes", lambda device: 32_000_000_000)
    assert patch_auto.patch_budget_bytes(CUDA, 0.0, 8.0) == 8_000_000_000
    assert patch_auto.patch_budget_bytes(CUDA, 0.0, 64.0) == 32_000_000_000


def test_the_largest_size_whose_scaled_probe_fits_is_chosen() -> None:
    shapes = []

    def measure(_model, shape, _device, _optimizer=None):
        shapes.append(shape)
        return shape[-2] * shape[-1] * 10  # 10 bytes per voxel

    resolve = auto_patch_resolver(
        torch.nn.Identity(), _config(), CUDA, measure=measure, budget=lambda d, m: 48 * 48 * 10
    )
    chosen, record = resolve((64, 40))
    assert shapes == [(2, 2, 16, 16), (2, 2, 32, 32)]
    assert chosen == (48, 40)  # 48 fits; 64 would be 64x40 = 25600 bytes > 23040
    assert record["safety_margin"] == pytest.approx(0.1) and record["budget_bytes"] == 23040


def test_nothing_fitting_raises() -> None:
    resolve = auto_patch_resolver(
        torch.nn.Identity(), _config(), CUDA, measure=lambda *a: 10**9, budget=lambda d, m: 1
    )
    with pytest.raises(MemoryBudgetError):
        resolve((64, 64))


@pytest.mark.parametrize("margin", [-0.1, 1.0])
def test_a_margin_outside_zero_one_is_refused(margin) -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        auto_patch_resolver(torch.nn.Identity(), _config(margin=margin), CUDA)


def test_auto_on_cpu_is_refused() -> None:
    with pytest.raises(ValueError, match="measures CUDA memory"):
        auto_patch_resolver(torch.nn.Identity(), _config(), torch.device("cpu"))


def test_a_failing_probe_names_the_way_out() -> None:
    def measure(*_a):
        raise RuntimeError("bad input")

    resolve = auto_patch_resolver(torch.nn.Identity(), _config(), CUDA, measure=measure)
    with pytest.raises(ValueError, match=r"declare data\.sampling\.patch_size"):
        resolve((64, 64))


def test_the_probe_step_is_undone_parameters_state_grads_and_rng() -> None:
    from spectramr.infrastructure.training.builders.patch_auto import (
        probe_step,
        restored_after_step,
    )

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    rng = torch.random.get_rng_state()
    with restored_after_step(model, optimizer):
        probe_step(model, torch.randn(8, 4), optimizer)
        assert optimizer.state  # Adam allocated its moments
        assert not torch.equal(model[0].weight, before["0.weight"])
    after = model.state_dict()
    assert all(torch.equal(after[k], v) for k, v in before.items())
    assert not optimizer.state and all(p.grad is None for p in model.parameters())
    assert torch.equal(torch.random.get_rng_state(), rng)


def test_the_planned_size_with_its_optimizer_state_fits_the_budget() -> None:
    model = torch.nn.Linear(4, 4)
    optimizer = torch.optim.Adam(model.parameters())
    state_bytes = 2 * sum(p.numel() * 4 for p in model.parameters())  # Adam: two fp32 moments

    def measure(_model, shape, _device, opt=None):
        activations = shape[-2] * shape[-1] * 10
        return activations + (state_bytes if opt is optimizer else 0)

    budget = 48 * 48 * 10
    resolve = auto_patch_resolver(
        model, _config(), CUDA, optimizer=optimizer, measure=measure, budget=lambda d, m: budget
    )
    chosen, record = resolve((64, 64))
    assert record["optimizer_step"] is True
    assert record["chosen_cost_bytes"] <= budget
    # The state is fixed in size: the fit recovers it rather than scaling it with the patch.
    assert record["fixed_bytes"] == state_bytes
    assert record["bytes_per_voxel"] == pytest.approx(10)
    # Without the optimizer state 48 would fit; with it, the next size down is chosen.
    assert chosen == (32, 32)


def test_measure_step_bytes_uses_the_device_backend(monkeypatch) -> None:
    from tests.utils.fake_cuda_backend import FakeCudaBackend

    fake = FakeCudaBackend()
    monkeypatch.setattr(patch_auto, "backend_for", lambda device: fake)
    peak = patch_auto.measure_step_bytes(torch.nn.Linear(2, 2), (1, 2), torch.device("cpu"))
    assert peak == fake.peak - fake.allocated
    assert [c[0] for c in fake.calls].count("synchronize") == 2
