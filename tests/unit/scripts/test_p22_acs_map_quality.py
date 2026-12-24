"""``scripts/kspace_filling/p22_acs_map_quality.py``: the pure parts, on synthetic inputs.

The calibration run itself builds loaders and is never called here. What is checked is the line
mask the estimator is fed, the summary read from ``calibration_rows.csv``, and the verdict,
including the two ways it must not report a pass: a fraction above 0.10 and a run that raised.
"""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

SCRIPT = (
    Path(__file__).resolve().parents[3] / "scripts" / "kspace_filling" / "p22_acs_map_quality.py"
)
SPEC = importlib.util.spec_from_file_location("p22_acs_map_quality", SCRIPT)
p22 = importlib.util.module_from_spec(SPEC)
sys.modules["p22_acs_map_quality"] = p22
SPEC.loader.exec_module(p22)


def test_line_keep_is_the_central_block() -> None:
    keep = p22.line_keep(32, 5)
    assert int(keep.sum()) == 5 and bool(keep[16]) and bool(keep[14]) and not bool(keep[13])


@pytest.mark.parametrize("pe_axis", [-1, -2])
def test_estimator_sees_only_the_central_lines_on_the_phase_encode_axis(
    monkeypatch, pe_axis: int
) -> None:
    seen: dict[str, Any] = {}

    def fake(measurement: torch.Tensor, *, config: object, log_scaled: bool) -> torch.Tensor:
        seen["m"], seen["cfg"] = measurement, config
        return measurement

    import spectramr.infrastructure.physics.coil_sensitivity as cs

    monkeypatch.setattr(cs, "estimate_smaps_from_measurement", fake)
    inp = torch.ones(1, 4, 24, 24)
    p22.maps_from_lines(
        inp, 6, pe_axis=pe_axis, method="power_iter", acs_size=24, kernel_size=6, log_scaled=False
    )
    lines = seen["m"].amax(dim=tuple(d for d in range(4) if d != pe_axis % 4))
    assert int((lines > 0).sum()) == 6
    est = seen["cfg"]["physics"]["coil_processing"]["estimation"]
    assert est == {"method": "power_iter", "acs_size": 24, "kernel_size": 6}


def _rows(path: Path, bias_identity: float, bias_projection: float, floor: float) -> None:
    with (path / "calibration_rows.csv").open("w", newline="") as handle:
        w = csv.DictWriter(handle, ["estimator", "bias_squared", "noise_floor", "nex_equivalent"])
        w.writeheader()
        for _ in range(3):
            w.writerow(
                {
                    "estimator": "identity",
                    "bias_squared": bias_identity,
                    "noise_floor": floor,
                    "nex_equivalent": 1,
                }
            )
            w.writerow(
                {
                    "estimator": "projection",
                    "bias_squared": bias_projection,
                    "noise_floor": "",
                    "nex_equivalent": 4.9,
                }
            )
        w.writerow(
            {
                "estimator": "projection",
                "bias_squared": "nan",
                "noise_floor": "",
                "nex_equivalent": "nan",
            }
        )


def test_fractions_reads_added_bias_over_the_floor(tmp_path: Path) -> None:
    _rows(tmp_path, 0.0, 0.005, 1.0)
    f = p22.fractions(tmp_path)
    assert f["added_over_floor"] == pytest.approx(0.005)
    assert f["nex_projection"] == pytest.approx(4.9)


@pytest.mark.parametrize(("added", "expected"), [(0.05, False), (0.10, False), (0.11, True)])
def test_verdict_falsifies_only_above_ten_percent(added: float, expected: bool) -> None:
    report = {
        "power_iter_lines5": {"added_over_floor": added},
        "power_iter_lines24": {"added_over_floor": 0.0},
    }
    v = p22.verdict(report, "power_iter", [24, 5])
    assert v["acs"] == 5 and v["FALSIFIED"] is expected


def test_a_run_that_raised_is_an_error_not_a_pass() -> None:
    report = {"espirit_lines5": {"error": "RuntimeError: rank deficient"}}
    assert p22.verdict(report, "espirit", [5])["FALSIFIED"] == "ERROR"
    assert p22.verdict({}, "espirit", [5])["FALSIFIED"] == "ERROR"
