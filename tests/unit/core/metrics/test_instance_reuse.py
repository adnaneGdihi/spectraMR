"""Network metrics are built once per run, at the same RNG cost and with no carried state."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from spectramr.core.metrics import instance_reuse as ir
from spectramr.core.metrics.computer import ValidationMetricsComputer
from spectramr.core.metrics.registry import MetricsRegistry
from spectramr.core.metrics.types import MetricSpec, ValidationMetricsConfig

pytestmark = pytest.mark.unit


class _Accumulator(nn.Module):
    """A torchmetrics-like child: keeps every score until ``reset``."""

    def __init__(self) -> None:
        super().__init__()
        self.scores: list[torch.Tensor] = []

    def reset(self) -> None:
        self.scores.clear()


class _Network(nn.Module):
    """Draws its weights, then loads others over them, as a pretrained backbone does."""

    built = 0

    def __init__(self) -> None:
        super().__init__()
        type(self).built += 1
        self.net = nn.Sequential(nn.Conv2d(1, 5, 3), nn.Linear(7, 3))
        for p in self.net.parameters():
            nn.init.constant_(p, 0.5)
        self.inner = _Accumulator()

    def forward(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        score = (self.net[0](preds) - self.net[0](target)).abs().mean()
        self.inner.scores.append(score)
        return score


class _Drawing(_Network):
    """Also draws in a way the replay does not cover."""

    built = 0

    def __init__(self) -> None:
        super().__init__()
        self.noise = torch.randn(3)


class _Summary:
    summarize = True
    built = 0

    def __init__(self) -> None:
        type(self).built += 1
        self.seen = 0

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        self.seen += 1

    def compute(self) -> float:
        return float(self.seen)


def _computer(monkeypatch, **classes: type) -> ValidationMetricsComputer:
    real = MetricsRegistry.get
    for cls in classes.values():
        cls.built = 0  # ty: ignore[missing-attribute]
    monkeypatch.setattr(
        MetricsRegistry,
        "get",
        lambda name, **kw: classes[name]() if name in classes else real(name, **kw),
    )
    config = ValidationMetricsConfig(
        metrics=[MetricSpec.from_name(n) for n in classes], primary_metric=next(iter(classes))
    )
    return ValidationMetricsComputer(config, device="cpu")


def _pair() -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(3)
    return torch.rand(2, 1, 8, 8, generator=g), torch.rand(2, 1, 8, 8, generator=g)


def test_two_passes_build_the_network_once_and_the_summary_metric_twice(monkeypatch) -> None:
    computer = _computer(monkeypatch, lpips=_Network, fid=_Summary)
    values = []
    for _ in range(2):
        computer.reset()
        values.append((computer.compute(*_pair()), computer.finalize()))
    assert _Network.built == 1
    assert _Summary.built == 2
    assert values[0] == values[1]
    assert values[1][1] == {"fid": 1.0}  # the first pass's update did not cross the reset


def test_reuse_leaves_the_cpu_stream_where_a_construction_would(monkeypatch) -> None:
    computer = _computer(monkeypatch, lpips=_Network)
    computer.compute(*_pair())
    computer.reset()
    torch.manual_seed(11)
    _Network()
    expected = torch.get_rng_state()
    torch.manual_seed(11)
    computer.compute(*_pair())
    assert torch.equal(torch.get_rng_state(), expected)


@pytest.mark.parametrize("words", [0, 1, 2, 623, 624, 625, 2 * ir._CHUNK, 5 * ir._CHUNK + 3])
def test_advance_matches_float32_uniform_draws(words: int) -> None:
    torch.manual_seed(5)
    torch.empty(words).uniform_()
    expected = torch.get_rng_state()
    torch.manual_seed(5)
    ir.advance_cpu_stream(words)
    assert torch.equal(torch.get_rng_state(), expected)


def test_reset_clears_the_scores_a_kept_network_accumulated(monkeypatch) -> None:
    computer = _computer(monkeypatch, lpips=_Network)
    for _ in range(3):
        computer.compute(*_pair())
    instance = computer._metric_instances["lpips"]
    assert len(instance.inner.scores) == 3
    computer.reset()
    assert instance.inner.scores == []


def test_a_constructor_that_draws_otherwise_is_rebuilt(monkeypatch) -> None:
    computer = _computer(monkeypatch, lpips=_Drawing)
    for _ in range(2):
        computer.reset()
        computer.compute(*_pair())
    assert _Drawing.built == 2


def test_a_metric_that_is_not_listed_is_rebuilt(monkeypatch) -> None:
    computer = _computer(monkeypatch, psnr=_Network)
    for _ in range(2):
        computer.reset()
        computer.compute(*_pair())
    assert _Network.built == 2


def test_the_listed_names_are_registered_and_not_summary_metrics() -> None:
    for name in ir.NETWORK_METRICS:
        assert MetricsRegistry.is_registered(name)
    assert not ir.NETWORK_METRICS & {"fid", "kid", "inception_score", "med_fid"}
