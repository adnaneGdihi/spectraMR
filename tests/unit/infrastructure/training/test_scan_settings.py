"""Every draw lands inside the limits, the ranges and the writer's raster."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.training.scan_limits import relative_sar
from spectramr.infrastructure.training.scan_settings import PARAMS, FamilyBox, Floors, setting

FLOORS = Floors(b=[0.0, 500.0, 1000.0], te=[10.2, 41.7, 51.2], tr_margin=4.7, ti_margin=5.8)
BOXES = {
    "spin_echo": {"tr_ms": (50, 5000), "te_ms": (5, 150), "b_value": (0, 1000), "averages": (1, 4)},
    "gradient_echo": {"tr_ms": (5, 1000), "te_ms": (2, 40), "flip_deg": (5, 90)},
    "inversion_recovery": {"tr_ms": (1000, 8000), "te_ms": (5, 100), "ti_ms": (100, 2500)},
}


def _box(family: str, lines: int = 16) -> FamilyBox:
    ranges = {"ti_ms": None, "flip_deg": None, "b_value": None, "averages": (1, 1)}
    return FamilyBox(family, SimpleNamespace(**(ranges | BOXES[family])), FLOORS, lines)


@pytest.mark.parametrize("family", list(BOXES))
def test_random_fractions_never_leave_the_limits(family: str) -> None:
    box, gen = _box(family), torch.Generator().manual_seed(0)
    sar_max, played = 2e4, 0
    for _ in range(2000):
        fractions = torch.rand(len(PARAMS), generator=gen).tolist()
        left = float(torch.rand((), generator=gen)) * 200
        values = setting(box, fractions, left, 3.0, sar_max, 3.0)
        if values is None:
            continue
        played += 1
        protocol = SimpleNamespace(file=None, family=family, **{"flip_deg": None} | values)
        assert values["tr_ms"] * 1e-3 * box.lines * values["averages"] <= left + 1e-6
        assert relative_sar(protocol, 3.0, 3.0) <= sar_max * (1 + 1e-9)
        for name in ("tr_ms", "te_ms", "ti_ms", "flip_deg"):
            if name in values:
                low, high = BOXES[family][name]
                assert low - 1e-9 <= values[name] <= high + 1e-9
                assert math.isclose(values[name] * 10, round(values[name] * 10))
        if family == "spin_echo":
            assert values["b_value"] == 0 or values["b_value"] >= 25
            assert values["te_ms"] >= FLOORS.te_floor(values["b_value"]) - 1e-9
        assert values["tr_ms"] - values["te_ms"] - values.get("ti_ms", 0.0) >= 4.7 - 1e-6
    assert played > 500


def test_a_scan_that_cannot_fit_is_refused() -> None:
    assert setting(_box("spin_echo"), [0.5] * 6, 0.1, 3.0, None, 3.0) is None
