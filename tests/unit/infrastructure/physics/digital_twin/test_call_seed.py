"""The twin's seedless forward draws its seed from the run's ``twin_degradation`` stream."""

from __future__ import annotations

import random

import pytest
import torch

from spectramr.core import seeding
from spectramr.core.seeding import SeedPlan
from spectramr.infrastructure.physics.digital_twin.call_seed import draw_call_seed
from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator

pytestmark = pytest.mark.unit


@pytest.fixture()
def clean() -> torch.Tensor:
    g = torch.Generator().manual_seed(3)
    return torch.complex(
        torch.randn(1, 1, 16, 16, generator=g), torch.randn(1, 1, 16, 16, generator=g)
    )


def _twin() -> DigitalTwinSimulator:
    flags = {
        f"enable_{s}": False
        for s in ("motion", "b0", "b1", "undersampling", "gibbs", "chemical_shift", "eddy_current")
    }
    return DigitalTwinSimulator(im_size=(16, 16), **flags)


def _out(plan: SeedPlan | None, clean: torch.Tensor, monkeypatch) -> torch.Tensor:
    monkeypatch.setattr(seeding, "_ACTIVE", plan)
    random.seed(11)
    return _twin()(clean, snr_target=10.0, degradation_only=True)[0]


def test_same_run_seed_gives_identical_twin_output(clean, monkeypatch) -> None:
    a = _out(SeedPlan(master=5), clean, monkeypatch)
    assert torch.equal(a, _out(SeedPlan(master=5), clean, monkeypatch))
    assert not torch.equal(a, _out(SeedPlan(master=6), clean, monkeypatch))


def test_the_twin_degradation_override_changes_the_degradation(clean, monkeypatch) -> None:
    base = _out(SeedPlan(master=5), clean, monkeypatch)
    pinned = _out(SeedPlan(master=5, overrides=(("twin_degradation", 9),)), clean, monkeypatch)
    assert not torch.equal(base, pinned)


def test_the_call_seed_does_not_consume_the_torch_stream(clean, monkeypatch) -> None:
    monkeypatch.setattr(seeding, "_ACTIVE", SeedPlan(master=5))
    torch.manual_seed(0)
    before = torch.rand(1)
    torch.manual_seed(0)
    _twin()(clean, snr_target=10.0, degradation_only=True)
    assert torch.equal(torch.rand(1), before)


def test_without_a_plan_the_call_seed_raises(monkeypatch) -> None:
    monkeypatch.setattr(seeding, "_ACTIVE", None)
    with pytest.raises(RuntimeError, match="no SeedPlan"):
        draw_call_seed()


def test_golden_call_seed_for_a_pinned_host_stream(monkeypatch) -> None:
    monkeypatch.setattr(seeding, "_ACTIVE", SeedPlan(master=42, data_rank=1))
    random.seed(0)
    assert draw_call_seed() == SeedPlan(master=42, data_rank=1).stream(
        "twin_degradation", random.Random(0).getrandbits(31)
    )


def test_a_twin_forward_without_a_seed_or_plan_raises(clean, monkeypatch) -> None:
    with pytest.raises(RuntimeError, match="no SeedPlan"):
        _out(None, clean, monkeypatch)


def test_an_explicit_seed_needs_no_plan(clean, monkeypatch) -> None:
    monkeypatch.setattr(seeding, "_ACTIVE", None)
    out = _twin()(clean, snr_target=10.0, degradation_only=True, seed=3)[0]
    assert torch.equal(out, _twin()(clean, snr_target=10.0, degradation_only=True, seed=3)[0])
