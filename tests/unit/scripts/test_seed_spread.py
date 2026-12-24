"""``scripts/kspace_filling/seed_spread.py``: sigma_s and the minimal detectable effect, from planted runs of known spread.

Three runs log ``val_psnr_8x`` at steps 100 and 200 with values chosen so the sample standard
deviation is exact. The matched pass must be the last one every run reached, an earlier pass is
selectable, and the MDE must follow its formula (normal and Student-t) rather than a constant.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "kspace_filling" / "seed_spread.py"
SPEC = importlib.util.spec_from_file_location("seed_spread", SCRIPT)
ss = importlib.util.module_from_spec(SPEC)
sys.modules["seed_spread"] = ss
SPEC.loader.exec_module(ss)

# (step 100, step 200) per seed; run c stops at step 100, so the common pass is 100
VALUES = {"a": [(100, 30.0), (200, 31.0)], "b": [(100, 30.5), (200, 31.4)], "c": [(100, 31.0)]}


def _runs(root: Path) -> list[Path]:
    dirs = []
    for name, rows in VALUES.items():
        d = root / name
        (d / "logs").mkdir(parents=True)
        with (d / "logs" / "validation_metrics.csv").open("w", newline="") as h:
            w = csv.writer(h)
            w.writerow(["step", "val_psnr_8x", "val_nmse_8x"])
            w.writerows([[s, v, 1.0] for s, v in rows])
        dirs.append(d)
    return dirs


def test_sigma_is_the_sample_std_at_the_common_pass(tmp_path: Path) -> None:
    runs = _runs(tmp_path)
    out = tmp_path / "s.json"
    assert ss.main(["--runs", *map(str, runs), "--metrics", "psnr_8x$", "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    row = report["metrics"]["val_psnr_8x"]
    assert sorted(report["passes"].values()) == [100, 100, 100]
    assert row["std"] == pytest.approx(statistics.stdev([30.0, 30.5, 31.0]))
    assert "val_nmse_8x" not in report["metrics"]


def test_an_explicit_step_picks_the_last_pass_at_or_before_it(tmp_path: Path) -> None:
    runs = _runs(tmp_path)
    from spectramr.infrastructure.reporting.aggregator import aggregate_many

    f = aggregate_many(runs[:2], method_names=["a", "b"])
    assert sorted(ss.pick_steps(f, 150).values()) == [100, 100]
    assert sorted(ss.pick_steps(f, 999).values()) == [200, 200]
    with pytest.raises(SystemExit):
        ss.pick_steps(f, 50)


def test_mde_follows_its_formula_and_t_is_wider_than_normal() -> None:
    [row] = ss.mde_table(2.0, ((3, 5),), alpha=0.05, power=0.80)
    scale = math.sqrt(1 / 3 + 1 / 5)
    assert row["mde_sigma_normal"] == pytest.approx((1.959964 + 0.841621) * scale, rel=1e-5)
    assert row["mde_sigma_t"] > row["mde_sigma_normal"]
    assert row["mde_normal"] == pytest.approx(2.0 * row["mde_sigma_normal"])
    [three_three] = ss.mde_table(1.0, ((3, 3),), 0.05, 0.80)
    assert three_three["mde_sigma_normal"] == pytest.approx(
        2.29, abs=0.01
    )  # the review's "about 2.3 sigma_s"


def test_sigma_interval_is_wide_for_three_runs() -> None:
    lo, hi = ss.sigma_interval(1.0, 3)
    assert lo < 0.6 and hi > 6


def test_one_run_is_not_a_spread(tmp_path: Path) -> None:
    runs = _runs(tmp_path)
    assert ss.main(["--runs", str(runs[0]), "--metrics", "psnr_8x$"]) == 2


def test_a_failed_read_writes_no_output_file(tmp_path: Path) -> None:
    runs = _runs(tmp_path)
    out = tmp_path / "s.json"
    assert ss.main(["--runs", str(runs[0]), "--metrics", "psnr_8x$", "--out", str(out)]) == 2
    assert not out.exists()
    assert ss.main(["--runs", *map(str, runs), "--metrics", "psnr_8x$", "--out", str(out)]) == 0
    assert not out.with_name("s.json.tmp").exists()
    assert "mde" in json.loads(out.read_text())["metrics"]["val_psnr_8x"]
