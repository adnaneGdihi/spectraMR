"""Settings ranges are refused when a family does not read them or lacks one it needs."""

from __future__ import annotations

import pytest

from spectramr.config.schemas.training.scan_settings import ScanSettingsSchema

SPIN = {"tr_ms": [100, 5000], "te_ms": [10, 100]}


@pytest.mark.parametrize(
    "families, message",
    [
        ({"spin_echo": {**SPIN, "flip_deg": [5, 90]}}, "does not read"),
        ({"gradient_echo": SPIN}, "needs"),
        (
            {"inversion_recovery": {**SPIN, "ti_ms": [100, 900], "ideal_spoiling": True}},
            r"does not read \['ideal_spoiling'\]",
        ),
        ({"spin_echo": {**SPIN, "b_value": [1, 800]}}, "at least 25"),
        ({"spin_echo": {**SPIN, "te_ms": [100, 10]}}, "lowest <= highest"),
        ({"balanced_ssfp": SPIN}, r"needs \['flip_deg'\]"),
        ({"no_such_family": SPIN}, "Input should be"),
        ({}, "at least 1"),
    ],
)
def test_bad_ranges_are_refused(families: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ScanSettingsSchema(families=families)


def test_a_good_block_is_accepted() -> None:
    assert ScanSettingsSchema(families={"spin_echo": {**SPIN, "b_value": [0, 800]}}).slots == 12


def test_a_scan_of_a_family_has_what_the_ranges_fix() -> None:
    row = ScanSettingsSchema(
        families={"spin_echo": {**SPIN, "matrix": 32, "ideal_spoiling": True}}
    ).families["spin_echo"]
    scan = row.protocol("spin_echo", {"tr_ms": 300.0, "te_ms": 20.0})
    assert (scan.matrix, scan.ideal_spoiling, scan.tr_ms) == (32, True, 300.0)
