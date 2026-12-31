"""Arms are paired with their baseline over subjects, or listed with why they cannot be."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from spectramr.infrastructure.reporting.hub.paired import (
    compare_campaign,
    read_test_slices,
    tally,
)

SUBJECTS = 8


def _csv(path: Path, shift: float = 0.0, *, subjects: int = SUBJECTS, noise: float = 0.01) -> str:
    rng = np.random.default_rng(int(1000 * abs(shift)) + 1)
    lines = [
        "subject_id,contrast,file_id,slice_index,val_psnr,val_nex_equivalent,val_zf_psnr,val_loss"
    ]
    for s in range(subjects):
        for z in range(3):
            v = 30 + s + shift + noise * rng.normal()
            lines.append(f"s{s},T1,f,{z},{v},{4 + shift},20,1")
    path.write_text("\n".join(lines) + "\n")
    return path.name


def _run(rid: str, **extra: object) -> dict:
    return {"id": rid, "R": 4.0, "pattern": "poisson", **extra}


def _test(rid: str, csv: str | None, **extra: object) -> dict:
    return {
        "run": rid,
        "variant": "inference",
        "manifest": "m.json",
        "weights_iteration": 100,
        "slices_csv": csv,
        **extra,
    }


def _compare(tmp_path: Path, arm: dict, run: dict | None = None) -> dict:
    base = _test("base", _csv(tmp_path / "base.csv"))
    runs = [_run("base"), run or _run("arm")]
    return compare_campaign(runs, [base, arm], {"arm": "base", "base": "base"}, tmp_path)


def _reason(folders: dict) -> str:
    assert folders["inference"]["rows"] == []
    return folders["inference"]["skipped"][0]["reason"]


@pytest.mark.parametrize(("shift", "outcome"), [(1.0, "better"), (-1.0, "worse")])
def test_outcome_follows_the_metric_direction(tmp_path: Path, shift: float, outcome: str) -> None:
    res = _compare(tmp_path, _test("arm", _csv(tmp_path / "arm.csv", shift)))["inference"]
    rows = {r["metric"]: r for r in res["rows"]}
    # The input's own score and the training objective are not results of the arm.
    assert set(rows) == {"psnr", "nex_equivalent"}
    assert rows["psnr"]["outcome"] == outcome
    assert (
        rows["psnr"]["low"] < shift < rows["psnr"]["high"]
        or abs(rows["psnr"]["diff"] - shift) < 0.05
    )
    assert (rows["psnr"]["n_subjects"], rows["psnr"]["n_slices"]) == (SUBJECTS, 3 * SUBJECTS)
    # Compared as 1/N_eq, so more NEX is a negative difference and still "better".
    assert np.sign(rows["nex_equivalent"]["diff"]) == -np.sign(shift)
    assert rows["nex_equivalent"]["outcome"] == outcome
    assert tally(res["rows"])["psnr"][outcome] == 1


def test_identical_arms_are_unclear_and_serialise(tmp_path: Path) -> None:
    res = _compare(tmp_path, _test("arm", _csv(tmp_path / "arm.csv")))
    assert {r["outcome"] for r in res["inference"]["rows"]} == {"unclear"}
    json.dumps(res, allow_nan=False)


def test_one_subject_gives_no_verdict(tmp_path: Path) -> None:
    arm = _test("arm", _csv(tmp_path / "arm.csv", 1.0, subjects=1))
    assert "fewer than two" in _reason(_compare(tmp_path, arm))


def test_other_manifest_and_missing_rows_are_reasons(tmp_path: Path) -> None:
    arm = _test("arm", _csv(tmp_path / "arm.csv", 1.0), manifest="other.json")
    assert "different manifest" in _reason(_compare(tmp_path, arm))
    assert "no per-slice rows" in _reason(_compare(tmp_path, _test("arm", None)))


def test_untested_baseline_is_a_reason(tmp_path: Path) -> None:
    arm = _test("arm", _csv(tmp_path / "arm.csv"))
    res = compare_campaign([_run("base"), _run("arm")], [arm], {"arm": "base"}, tmp_path)
    assert "baseline has no test score" in _reason(res)


def test_no_baseline_compares_nothing(tmp_path: Path) -> None:
    arm = _test("arm", _csv(tmp_path / "arm.csv"))
    assert compare_campaign([_run("arm")], [arm], {}, tmp_path) == {}


def test_other_sampling_or_step_is_stated(tmp_path: Path) -> None:
    arm = _test("arm", _csv(tmp_path / "arm.csv", 1.0), weights_iteration=50)
    res = _compare(tmp_path, arm, _run("arm", R=8.0))["inference"]
    assert res["caveats"]["arm"] == [
        "sampled differently from its baseline",
        "tested at step 50, baseline at 100",
    ]


def test_repeated_slice_identity_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "x.csv"
    path.write_text("subject_id,contrast,slice_index,val_psnr\ns1,T1,0,30\ns1,T1,0,31\n")
    with pytest.raises(ValueError, match="repeat a slice identity"):
        read_test_slices(path)
