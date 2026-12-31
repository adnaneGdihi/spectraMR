"""Scan time and relative SAR of a menu row."""

from __future__ import annotations

import math
from typing import Any

import pytest

from spectramr.config.schemas.data.scanner_twin_families import FAMILY_ROWS
from spectramr.config.schemas.data.scanner_twin_protocol import ScannerTwinProtocolSchema
from spectramr.config.schemas.data.scanner_twin_trajectories import NONCARTESIAN
from spectramr.infrastructure.training.scan_limits import (
    FLIPS,
    largest_flip,
    relative_sar,
    scan_seconds,
    shortest_tr,
)


def _row(**over: Any) -> ScannerTwinProtocolSchema:
    block: dict[str, Any] = {"tr_ms": 2000, "te_ms": 20, **over}
    return ScannerTwinProtocolSchema(**block)


def test_time_is_repetitions_times_averages() -> None:
    assert scan_seconds(_row(), 64) == pytest.approx(128.0)
    assert scan_seconds(_row(), 64, 3) == pytest.approx(384.0)
    train = _row(family="fast_spin_echo", echo_train=8, echo_spacing_ms=10)
    assert scan_seconds(train, 65) == pytest.approx(18.0)
    one_shot = _row(family="echo_planar", averages=2)
    assert scan_seconds(one_shot, 64) == pytest.approx(4.0)


def test_relative_sar_grows_with_field_squared_and_flip_squared() -> None:
    low = relative_sar(_row(), 1.5, 3.0)
    assert relative_sar(_row(), 3.0, 3.0) == pytest.approx(4 * low)
    energy = (math.pi / 2) ** 2 + math.pi**2
    assert low == pytest.approx(1.5**2 * energy / 0.003 / 2.0)


@pytest.mark.parametrize(
    ("family", "sar", "more"),
    [("gradient_echo", 2e4, {}), ("spin_echo_planar", 2e5, {})],
)
def test_the_largest_angle_leaves_room_for_the_other_pulses(family, sar, more) -> None:
    flip = largest_flip(200.0, 3.0, sar, 3.0, family)
    row = _row(family=family, tr_ms=200, flip_deg=flip, **more)
    assert 0 < flip < 180 and relative_sar(row, 3.0, 3.0) == pytest.approx(sar)


def test_every_family_an_agent_can_play_has_flip_angles() -> None:
    families = ScannerTwinProtocolSchema.model_json_schema()["properties"]["family"]["enum"]
    assert set(families) - set(NONCARTESIAN) - set(FAMILY_ROWS) == set(FLIPS)


def test_the_shortest_repetition_and_the_largest_flip_invert_one_another() -> None:
    tr = shortest_tr("gradient_echo", 30.0, 3.0, 1.5e5, 3.0)
    assert largest_flip(tr, 3.0, 1.5e5, 3.0) == pytest.approx(30.0)


def test_a_velocity_encoded_repetition_has_one_pulse() -> None:
    encoded = _row(family="phase_contrast", tr_ms=20, te_ms=6, flip_deg=20)
    plain = _row(family="gradient_echo", tr_ms=20, te_ms=6, flip_deg=20)
    assert relative_sar(encoded, 3.0, 3.0) == relative_sar(plain, 3.0, 3.0)
