"""The taller-than-square calibration box: its geometry, its refusals and its effect."""

from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError

from spectramr.config.schemas.physics import CoilEstimationConfig
from spectramr.infrastructure.physics import calibration_core as cc
from spectramr.infrastructure.physics.calibration_box import (
    core_rows,
    rows_defect,
    window_to_box,
)
from spectramr.infrastructure.physics.coil_sensitivity import (
    estimate_smaps_calibrated,
    extract_acs_region,
)

pytestmark = pytest.mark.unit


def _core(rows: int, n: int = 32, lines: int = 5) -> torch.Tensor:
    return window_to_box(torch.ones(n, n), rows, lines) > 0


def _kspace() -> torch.Tensor:
    return torch.randn(
        1, 4, 32, 32, dtype=torch.complex64, generator=torch.Generator().manual_seed(0)
    )


def test_the_window_is_the_acs_block_and_nothing_else() -> None:
    k = _kspace()
    out = window_to_box(k, 24, 5)
    assert torch.equal(extract_acs_region(out, (24, 5)), extract_acs_region(k, (24, 5)))
    assert int((out != 0).sum()) == 4 * 24 * 5


@pytest.mark.parametrize("rows", [5, 12, 24, 32])
def test_core_rows_reads_the_tallest_centred_box(rows: int) -> None:
    assert core_rows(_core(rows), 5) == rows


def test_planted_rows_outside_the_core_are_refused() -> None:
    assert rows_defect(24, 32, 32) is None
    assert rows_defect(None, 32, 0) is None
    assert "acs_rows <= 12" in (rows_defect(24, 32, 12) or "")


@pytest.mark.parametrize(("kept", "outcome"), [(32, cc.ADMITTED), (12, cc.REFUSED)])
def test_the_admission_checks_the_rows(kept: int, outcome: str) -> None:
    core = cc.CoreReading("kept", height=32, width=32, side=5, rows=kept)
    got = cc.calibration_admission(
        True, "guaranteed_core", lambda: ("power_iter", 5), lambda: core, 24
    )
    assert got.outcome == outcome


def test_the_estimator_reads_the_whole_box_and_only_the_box() -> None:
    k, args = _kspace(), {"log_scaled": False, "kernel_size": 5, "acs_size": 5}
    tall = estimate_smaps_calibrated(k, acs_rows=24, **args)
    boxed = estimate_smaps_calibrated(window_to_box(k, 24, 5), acs_rows=24, **args)
    assert torch.equal(tall, boxed)
    assert not torch.allclose(tall, estimate_smaps_calibrated(k, **args), atol=1e-2)


def test_rows_are_refused_where_they_mean_nothing() -> None:
    with pytest.raises(ValueError, match="power_iter"):
        estimate_smaps_calibrated(_kspace(), log_scaled=False, method="rss", acs_rows=24)
    with pytest.raises(ValidationError, match="power_iter"):
        CoilEstimationConfig(method="espirit", acs_size=5, acs_rows=24)
    with pytest.raises(ValidationError, match="below acs_size"):
        CoilEstimationConfig(acs_size=24, acs_rows=5)


def test_the_record_stamps_declared_rows() -> None:
    config = {"physics": {"coil_processing": {"estimation": {"acs_size": 5, "acs_rows": 24}}}}
    assert cc.calibration_record(config)["acs_rows"] == 24
