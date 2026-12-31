"""Settings as a model predicts them become a sequence that plays them."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from spectramr.infrastructure.physics.differentiable_scan import (
    NotPlayableError,
    Readouts,
    refuse_unplayed,
)
from spectramr.infrastructure.physics.scan_sequences import playable
from tests.unit.infrastructure.physics._small_scanner import N, small_slice

GRID = {"matrix": (32, 32), "fov_mm": (192.0, 192.0), "slice_mm": 5.0}


@pytest.mark.parametrize(
    ("asked", "family"),
    [
        ({"TR_ms": 503.2174, "TE_ms": 15.0361, "FA_deg": 88.0}, "spin_echo"),
        ({"TR_ms": 151.337, "TE_ms": 7.0419, "FA_deg": 31.4}, "gradient_echo"),
        ({"TR_ms": 4001.77, "TE_ms": 97.31, "FA_deg": 90.0, "echo_train": 9.2}, "fast_spin_echo"),
        (
            {"TR_ms": 8003.3, "TE_ms": 95.0, "FA_deg": 90.0, "echo_train": 16.0, "TI_ms": 2203.7},
            "fast_spin_echo",
        ),
    ],
)
def test_it_plays_what_was_asked_to_the_raster(asked, family):
    out = playable(asked, **GRID)
    assert out.family == family
    for name in ("TR_ms", "TE_ms", "TI_ms"):
        if name in asked:
            assert out.played[name] == pytest.approx(asked[name], abs=0.1)
    if family == "gradient_echo":
        assert out.played["FA_deg"] == asked["FA_deg"]
    reads = Readouts.of(out.sequence, 3.0, 6.0)
    assert float(reads.timing["tr"]) * 1e3 == pytest.approx(out.played["TR_ms"], abs=0.02)
    if family == "fast_spin_echo":
        assert 32 % out.played["echo_train"] == 0
        centre = reads.echo[reads.ky.abs().argmin()] + 1
        assert float(centre * reads.timing["esp"]) * 1e3 == pytest.approx(asked["TE_ms"], abs=0.1)
    else:
        assert float(reads.echo_time) * 1e3 == pytest.approx(out.played["TE_ms"], abs=0.05)


def test_settings_that_cannot_be_played_are_refused():
    with pytest.raises(ValueError, match="FA_deg"):
        playable({"TR_ms": 500.0, "TE_ms": 15.0}, **GRID)
    with pytest.raises(ValueError, match="diffusion"):
        playable({"TR_ms": 5e3, "TE_ms": 80.0, "FA_deg": 90.0, "b_s_per_mm2": 1000.0}, **GRID)
    with pytest.raises(ValueError):
        playable({"TR_ms": 5.0, "TE_ms": 15.0, "FA_deg": 20.0}, **GRID)


def test_a_stated_family_is_kept_or_refused():
    base = {"TR_ms": 200.0, "TE_ms": 12.0}
    assert (
        playable({**base, "FA_deg": 90.0, "family": "gradient_echo"}, **GRID).family
        == "gradient_echo"
    )
    assert playable({**base, "FA_deg": 70.0}, **GRID).family == "gradient_echo"
    for wrong, why in (
        ({"FA_deg": 70.0, "family": "spin_echo"}, "90 degrees"),
        ({"FA_deg": 30.0, "family": "gradient_echo", "echo_train": 8.0}, "echo train"),
        ({"FA_deg": 90.0, "family": "spiral"}, "spiral"),
        ({"FA_deg": 90.0, "TE_ms": 1.0}, "too short"),
    ):
        with pytest.raises(NotPlayableError, match=why):
            playable({**base, **wrong}, **GRID)


@pytest.mark.parametrize("flip", [5.0, 30.0, 90.0])
def test_fluid_has_settled_when_the_first_line_is_read(flip):
    out = playable({"TR_ms": 100.0, "TE_ms": 12.0, "FA_deg": flip}, **GRID)
    fluid = replace(small_slice(1), b1=torch.full((N, N), 0.8))
    fluid = replace(fluid, t1_ms=torch.full((N, N), 4500.0))
    refuse_unplayed(fluid, Readouts.of(out.sequence, 3.0, 6.0), torch.arange(N * N))


@pytest.mark.parametrize("extra", [{"echo_train": 8.0}, {"echo_train": 8.0, "TI_ms": 900.0}])
def test_fluid_has_settled_before_an_echo_train_too(extra):
    out = playable({"TR_ms": 2500.0, "TE_ms": 96.0, "FA_deg": 90.0, **extra}, **GRID)
    fluid = replace(small_slice(1), t1_ms=torch.full((N, N), 4500.0))
    refuse_unplayed(fluid, Readouts.of(out.sequence, 3.0, 6.0), torch.arange(N * N))


def test_a_stated_family_without_what_makes_it_one_is_not_played_as_another():
    base = {"TR_ms": 2500.0, "TE_ms": 24.0, "FA_deg": 90.0}
    for wrong, why in (
        ({"family": "inversion_recovery"}, "TI_ms is not stated"),
        ({"family": "inversion_recovery", "TI_ms": 0.0}, "TI_ms is not stated"),
        ({"family": "fast_spin_echo"}, "echo_train is not stated"),
        ({"family": "spin_echo", "TI_ms": 900.0}, "TI_ms of 900"),
    ):
        with pytest.raises(ValueError, match=why):
            playable({**base, **wrong}, **GRID)


def test_the_b_value_of_the_imaging_gradients_is_no_diffusion_weighting():
    stated = {"TR_ms": 500.0, "TE_ms": 15.0, "FA_deg": 90.0, "b_s_per_mm2": 0.76}
    assert playable(stated, **GRID).family == "spin_echo"
