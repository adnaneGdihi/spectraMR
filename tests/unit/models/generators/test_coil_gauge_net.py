"""CoilGaugeNet: equivariance, coil-count independence, scale, gradients, registration."""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch

from spectramr.core.metrics.coil_manifold import as_complex_coils, as_interleaved
from spectramr.models.generators.coil_gauge_net import CoilGaugeNet


def _net(seed: int = 0, **kwargs: object) -> CoilGaugeNet:
    torch.manual_seed(seed)
    net = CoilGaugeNet(8, 8, **{"fields": 4, "depth": 3, **kwargs})
    with torch.no_grad():
        for layer in net.layers:
            layer.mixing_weights.copy_(torch.tensor([1.0, 0.7, -0.4]))
    return net


@pytest.mark.parametrize("coils", [1, 4, 7])
@pytest.mark.parametrize(
    ("dtype", "bound"), [(torch.complex128, 1e-10), (torch.complex64, 1e-4)], ids=["c128", "c64"]
)
@pytest.mark.parametrize("window", [0, 5])
def test_unitary_equivariance(coils: int, dtype: torch.dtype, bound: float, window: int) -> None:
    net = _net(mixing_window=window)
    if dtype == torch.complex128:
        net.double()
    y = torch.randn(2, coils, 24, 32, dtype=dtype)
    u = torch.linalg.qr(torch.randn(coils, coils, dtype=dtype))[0]

    def run(k: torch.Tensor) -> torch.Tensor:
        return as_complex_coils(net(as_interleaved(k)))

    remix = lambda k: torch.einsum("ce,behw->bchw", u, k)  # noqa: E731
    with torch.no_grad():
        ref = remix(run(y))
        err = (run(remix(y)) - ref).norm() / ref.norm()
    assert float(err) <= bound


def test_one_state_dict_serves_every_coil_count() -> None:
    net = _net()
    for coils in (2, 4, 16):
        twin = CoilGaugeNet(2 * coils, 2 * coils, fields=4, depth=3)
        twin.load_state_dict(net.state_dict(), strict=True)
        assert twin(torch.randn(1, 2 * coils, 16, 16)).shape == (1, 2 * coils, 16, 16)


def test_zero_coil_changes_nothing() -> None:
    net = _net()
    x = torch.randn(2, 8, 24, 32)
    padded = torch.cat([x, torch.zeros(2, 2, 24, 32)], dim=1)
    with torch.no_grad():
        out, out_padded = net(x), net(padded)
    torch.testing.assert_close(out_padded[:, :8], out, rtol=1e-4, atol=1e-5)
    assert out_padded[:, 8:].abs().max() <= 1e-6


@pytest.mark.parametrize("factor", [0.01, 100.0])
def test_scale_equivariance(factor: float) -> None:
    net = _net()
    x = torch.randn(2, 8, 24, 32)
    with torch.no_grad():
        ref = factor * net(x)
        assert float((net(factor * x) - ref).norm() / ref.norm()) <= 1e-4


@pytest.mark.parametrize("window", [0, 5])
def test_gradients_are_finite_with_an_all_zero_sample(window: int) -> None:
    net = _net(mixing_window=window)
    x = torch.randn(2, 8, 24, 32)
    x[1] = 0
    x.requires_grad_(True)
    out = net(x)
    out.square().mean().backward()
    assert torch.isfinite(out).all()
    assert torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"in_channels": 7, "out_channels": 7},
        {"out_channels": 4},
        {"fields": 0},
        {"depth": 0},
        {"kernel_size": 2},
        {"mixing_degree": -1},
        {"mixing_window": 2},
    ],
)
def test_bad_values_raise(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        CoilGaugeNet(**{"in_channels": 8, "out_channels": 8, **kwargs})


def test_unknown_key_and_timesteps_raise() -> None:
    with pytest.raises(TypeError):
        CoilGaugeNet(8, 8, num_fields=3)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="timesteps"):
        _net()(torch.randn(1, 8, 8, 8), timesteps=torch.zeros(1))


def test_strategies_see_no_time_or_context_kwarg() -> None:
    from spectramr.infrastructure.training.strategies.mixins.utils import _callable_accepts_kwarg

    forward = _net().forward
    assert not _callable_accepts_kwarg(forward, "timesteps")
    assert not _callable_accepts_kwarg(forward, "mask")


def test_reachable_from_a_cold_registry_population() -> None:
    code = (
        "import spectramr.models.init_registry as i; i.populate_model_registry();"
        "from spectramr.models.registry import get_model_class;"
        "print(get_model_class('coil_gauge_net').__name__)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().endswith("CoilGaugeNet")
