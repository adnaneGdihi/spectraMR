"""The proposals of an untrained scan world model: their shape and what they are conditioned on."""

from __future__ import annotations

import pytest
import torch

from spectramr.core.scan_blocks import SETTINGS, setting_column
from spectramr.infrastructure.inference.scan_world_candidates import (
    _without_traces,
    scan_world_candidates,
)
from tests.unit.infrastructure.training.strategies.test_scan_world_strategy import (
    N,
    S,
    batch,
    network,
)  # fmt: skip

CPU = torch.device("cpu")


def _one() -> dict[str, torch.Tensor]:
    return {k: v[:1] for k, v in batch().items()}


def test_stated_settings_give_one_candidate():
    (only,) = scan_world_candidates(network(), _one(), CPU)
    assert only.settings is None
    assert set(only.maps) == {"t1_ms", "t2_ms", "pd", "adc", "b0_hz", "b1"}
    assert all(m.shape == (N, N) and m.isfinite().all() for m in only.maps.values())
    assert (only.maps["t1_ms"] > 0).all()


def test_drawn_settings_differ_and_repeat_with_the_seed():
    net = network()
    first, again, other = (
        scan_world_candidates(net, _one(), CPU, draws=3, seed=s) for s in (0, 0, 1)
    )
    assert len(first) == 3 and first[0].settings.shape == (S, len(SETTINGS))
    assert not torch.equal(first[0].settings, first[1].settings)
    assert torch.equal(first[2].settings, again[2].settings)
    assert not torch.equal(first[0].settings, other[0].settings)


def test_the_maps_answer_the_settings():
    a, b = scan_world_candidates(network(), _one(), CPU, draws=2)
    assert not torch.equal(a.maps["t1_ms"], b.maps["t1_ms"])


def test_a_drawn_inversion_or_diffusion_weighting_of_nearly_nothing_is_none():
    drawn = torch.full((1, 2, len(SETTINGS)), 0.004)
    drawn[0, 1, setting_column("ti_s")] = 0.9
    kept = _without_traces(drawn.clone())
    assert kept[0, :, setting_column("ti_s")].tolist() == pytest.approx([0.0, 0.9])
    assert kept[0, :, setting_column("b_ms_um2")].tolist() == [0.0, 0.0]
    assert (kept != drawn).sum() == 3
