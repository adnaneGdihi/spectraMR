"""``heldout_selector.rings_open``: refuse a judge selector the arm's masks make NaN."""

from __future__ import annotations

import pytest

from spectramr.infrastructure.validation.witness.checks.heldout_selector_checks import (
    closed_rings,
    heldout_selector_rings_open,
)
from spectramr.infrastructure.validation.witness.registry import Severity, get_witness_registry
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

MONITOR = "val_heldout_slope_dev_unmeasured_mean"


def _doc(acceleration_type: str = "density_nested", **undersampling) -> dict:
    """The headline arm's acceleration block at 256x256, selecting on the judge."""
    block = {
        "acceleration_type": acceleration_type,
        "base_acceleration": 1.0,
        "max_acceleration": 32.0,
        "center_fraction": 0.08,
        "min_center_fraction": 0.02,
        "acceleration_range": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0],
        "schedule_type": "step",
        "schedule_steps": 6,
        "mask_direction": "phase",
        "mask_seed": 42,
        "enforce_nested": True,
        **undersampling,
    }
    return {
        "model": {"model_type": "kspace_cold_diffusion"},
        "data": {
            "sampling": {"patch_size": [256, 256, 1]},
            "acquisition": {"phase_encode_axis": -1, "acquired_pe_lines": {"T1": 195}},
        },
        "undersampling": block,
        "training": {"diffusion": {"timesteps": 6}},
        "early_stopping": {"enabled": True, "metric": MONITOR, "mode": "min"},
    }


def _run(doc: dict):
    return heldout_selector_rings_open(WitnessSubject.for_ci(None, doc))


def test_registered_as_an_error() -> None:
    meta = get_witness_registry().get("heldout_selector.rings_open")
    assert meta is not None and meta.severity is Severity.ERROR


def test_the_cohort_masks_pass() -> None:
    verdict = _run(_doc())
    assert verdict.passed, verdict.message
    assert closed_rings(_doc()) == {}


def test_planted_a_low_pass_mask_closes_the_inner_rings_and_is_refused() -> None:
    """PLANTED: a centred low-pass keeps every bin below rho = 1/R; at 2x mid1 and mid2 close."""
    doc = _doc("low_pass")
    closed = closed_rings(doc)
    assert closed and set(closed[2.0]) >= {"mid1", "mid2"}
    verdict = _run(doc)
    assert not verdict.passed and "mid1" in verdict.message


def test_a_scored_rung_is_read_from_validation_cascade_levels() -> None:
    """The low-pass arm scored at 32x only: rho < 1/32 is measured, every ring is open."""
    doc = _doc("low_pass")
    doc["validation"] = {"cascade": {"levels": [32]}}
    assert closed_rings(doc) == {} and _run(doc).passed


@pytest.mark.parametrize("monitor", ["val_hfen_vs_zf_mean", None])
def test_an_arm_that_does_not_select_on_the_judge_is_not_checked(monitor) -> None:
    doc = _doc("low_pass")
    doc["early_stopping"]["metric"] = monitor
    assert _run(doc).passed
