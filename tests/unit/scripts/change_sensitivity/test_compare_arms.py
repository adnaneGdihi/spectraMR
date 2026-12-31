"""Arms are compared on shared slices, by subject, and a known ratio is recovered."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from tests.utils.repo_scripts import load_script_module

arms = load_script_module("scripts/change_sensitivity/compare_arms.py", "compare_arms")


def _write(folder: Path, scale: float, *, gain: float = 1.0, stale: bool = False) -> Path:
    """Twenty subjects of three slices with 30 blobs each; the null spread is ``scale``."""
    rng = np.random.default_rng(3)
    (folder / "test").mkdir(parents=True)
    rows = []
    for subject in range(20):
        for k in range(3):
            d = scale * rng.normal(size=30)
            sums = {"n": 30, "g": 30 * gain, "d": d.sum(), "dd": (d**2).sum()}
            row: dict[str, object] = {
                "iteration": 5,
                "subject_id": subject,
                "contrast": "T1",
                "slice_index": k,
                "repetition_group": 0,
            }
            measured = {"n": 30, "r": 2 * d.sum(), "rr": 4 * (d**2).sum()}
            row |= {f"val_change_mdc_{p}": v for p, v in sums.items()}
            rows.append({**row, **{f"val_change_mdc_input_{p}": v for p, v in measured.items()}})
            if stale:
                rows.append({**rows[-1], "iteration": 1, "val_change_mdc_dd": 1e6})
    with (folder / "test" / "validation_batches.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return folder


def test_a_known_ratio_and_its_interval(tmp_path: Path) -> None:
    a = arms.read_run(_write(tmp_path / "a", 1.0, stale=True))
    b = arms.read_run(_write(tmp_path / "b", 0.5, gain=0.8))
    value, ratio, low, high = arms.compare(a, b)["change_mdc"]
    assert ratio == pytest.approx(0.5 / 0.8, rel=1e-6)
    assert value == pytest.approx(1.96 * 0.5 / 0.8, rel=0.05)
    assert low <= ratio * 1.0001 and high >= ratio * 0.9999
    assert high - low < 0.01  # the same noise draw: a paired ratio has almost no spread


def test_a_run_is_compared_with_its_own_measured_lines(tmp_path: Path) -> None:
    a = arms.read_run(_write(tmp_path / "a", 1.0))
    ratio, _, low, high = arms.compare(a, a)["change_mdc_over_input"]
    assert ratio == pytest.approx(0.5, rel=1e-6)
    assert low <= ratio * 1.0001 and high >= ratio * 0.9999


def test_disjoint_runs_raise(tmp_path: Path) -> None:
    a = arms.read_run(_write(tmp_path / "a", 1.0))
    with pytest.raises(ValueError, match="subject"):
        arms.compare(a, {})


def test_a_folder_without_rows_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        arms.read_run(tmp_path)
