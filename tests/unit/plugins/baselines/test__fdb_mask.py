"""FDB's reverse schedule and the feasibility check that stands in for upstream's endless loop.

``check_bridge_feasible`` is a detector: it claims to know when ``create_mask`` would spin
forever. Each shape it rejects is planted here, and each verdict is checked against the
upstream function itself, run under a draw budget so a hang becomes a failure.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
import torch
from spectramr_baselines._fdb_mask import (
    bridge_test_steps,
    check_bridge_feasible,
    seeded_numpy,
)
from spectramr_baselines.fdb import _FDB_SCRIPT_UTIL, _ensure_upstream_on_sys_path

needs_fdb = pytest.mark.skipif(not _FDB_SCRIPT_UTIL.exists(), reason="FDB vendored upstream absent")

_SIZE, _STEPS = 32, 12


def _mask() -> torch.Tensor:
    """A phase-encode line mask whose centre covers ``create_mask``'s last radius (4.08)."""
    lines = torch.zeros(_SIZE)
    lines[11:22] = 1
    lines[::4] = 1
    return lines.expand(_SIZE, _SIZE).clone()


@pytest.mark.parametrize(("rate", "steps"), [(4, 1500), (8, 1750)])
def test_the_step_formula_reproduces_the_readme(rate: int, steps: int) -> None:
    """``sample.py`` is run at 1500 steps for R=4 and 1750 for R=8, trained at R'=2."""
    assert bridge_test_steps(1000, 2, rate) == steps


def test_a_rate_of_one_is_refused() -> None:
    with pytest.raises(ValueError, match="must exceed 1"):
        bridge_test_steps(1000, 1, 4)


def test_a_realised_rate_floors_exactly() -> None:
    """M4Raw's 8x rung keeps 24 of 256 lines: R = 32/3, and 1812.5 floors to 1812."""
    assert bridge_test_steps(1000, 2, Fraction(256, 24)) == 1812


def test_seeded_numpy_restores_the_callers_stream() -> None:
    np.random.seed(123)
    expected = np.random.rand(3)
    np.random.seed(123)
    with seeded_numpy(0):
        np.random.rand(100)
    assert np.array_equal(np.random.rand(3), expected)


# --- planted violations, one per way the schedule can fail ----------------


def _hole_inside_last_radius() -> torch.Tensor:
    """The final round cannot reach a hole at the centre."""
    mask = _mask()
    mask[_SIZE // 2, _SIZE // 2] = 0
    return mask


def _holes_only_mid_band() -> torch.Tensor:
    """Early rounds, whose radius still covers the mid band, find nothing to remove."""
    x = torch.arange(_SIZE, dtype=torch.float64)[:, None] - _SIZE / 2
    y = torch.arange(_SIZE, dtype=torch.float64)[None, :] - _SIZE / 2
    d = (x**2 + y**2).sqrt()
    return (~((d > 6) & (d < 9))).to(torch.float32)


def _narrow_centre_band() -> torch.Tensor:
    """The cohort's 32x shape: five central lines leave points inside the last radius."""
    lines = torch.zeros(_SIZE)
    lines[14:19] = 1
    return lines.expand(_SIZE, _SIZE).clone()


@pytest.mark.parametrize(
    "planted", [_hole_inside_last_radius, _holes_only_mid_band, _narrow_centre_band]
)
def test_an_unfinishable_schedule_is_named(planted) -> None:
    with pytest.raises(ValueError, match="cannot finish"):
        check_bridge_feasible(planted(), _STEPS, "singlecoil")


def test_a_line_mask_covering_the_last_radius_passes() -> None:
    check_bridge_feasible(_mask(), _STEPS, "singlecoil")


@needs_fdb
@pytest.mark.parametrize(
    ("build", "finishes"),
    [
        (_mask, True),
        (_hole_inside_last_radius, False),
        (_holes_only_mid_band, False),
        (_narrow_centre_band, False),
    ],
)
def test_the_verdict_matches_upstreams_create_mask(monkeypatch, build, finishes: bool) -> None:
    """Run the real ``create_mask`` with a draw budget: a hang must become the raise."""
    import importlib

    _ensure_upstream_on_sys_path()
    fdb = importlib.import_module("utils.fdb")
    bridge = fdb.DiffusionBridge(
        steps=_STEPS, undersampling_rate=2, image_size=_SIZE, data_type="singlecoil"
    )
    draws = {"n": 0}
    real = np.random.randint

    def bounded(*args, **kwargs):
        draws["n"] += 1
        if draws["n"] > 2_000_000:
            raise TimeoutError("create_mask did not finish")
        return real(*args, **kwargs)

    monkeypatch.setattr(np.random, "randint", bounded)
    mask = build()
    m_us = mask.expand(1, 2, -1, -1)
    if finishes:
        M = bridge.create_mask(m_us)
        assert np.array_equal(M[-1] == 0, mask.numpy() == 0), "every hole is removed by T"
    else:
        with pytest.raises(TimeoutError):
            bridge.create_mask(m_us)


@needs_fdb
@pytest.mark.parametrize(("level", "finishes"), [(2, True), (8, False), (32, False)])
def test_the_cohort_masks_are_feasible_at_2x_only(monkeypatch, level, finishes) -> None:
    """The cohort's 8x and 32x cores are narrower than ``create_mask``'s last radius.

    Real 256 x 256 cohort rung masks; the upstream routine runs under a draw cap
    (2x finishes in about 1.8 M draws), so a hang is a failure, not a stalled suite.
    """
    import importlib

    from spectramr_baselines._normalization import plane_acceleration
    from spectramr_baselines.strategy import build_scoring_ladder

    from spectramr.models.diffusion.cold_rung import rung_mask
    from tests.unit.plugins.baselines._cohort import ladder_config

    ladder = build_scoring_ladder(ladder_config(), None)
    rung = ladder.rungs[ladder.levels.index(level)]
    plane = torch.ones(1, 1, 256, 256, dtype=torch.complex64)
    mask = rung_mask(ladder.process, torch.full((1,), int(rung.timestep)), plane, None)
    steps = bridge_test_steps(1000, 2, plane_acceleration(mask))
    if finishes:
        check_bridge_feasible(mask[0, 0], steps, "singlecoil")
    else:
        with pytest.raises(ValueError, match="cannot finish"):
            check_bridge_feasible(mask[0, 0], steps, "singlecoil")

    _ensure_upstream_on_sys_path()
    fdb = importlib.import_module("utils.fdb")
    bridge = fdb.DiffusionBridge(
        steps=steps, undersampling_rate=2, image_size=256, data_type="singlecoil"
    )
    draws = {"n": 0}
    real = np.random.randint

    def bounded(*args, **kwargs):
        draws["n"] += 1
        if draws["n"] > 3_000_000:
            raise TimeoutError("create_mask did not finish")
        return real(*args, **kwargs)

    monkeypatch.setattr(np.random, "randint", bounded)
    with seeded_numpy(0):
        if finishes:
            bridge.create_mask(mask.expand(1, 2, -1, -1))
        else:
            with pytest.raises(TimeoutError):
                bridge.create_mask(mask.expand(1, 2, -1, -1))
