"""Tests for ``verify_stage_a.py``: the calibration artifact and the calibrated validation pass against the spec's falsifiers."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path

import pytest

from tests.unit.scripts.kp_verify_helpers import install_stubs, load, write_json

vm, vs = load("verify_model"), load("verify_stage_a")
ARM = "arm_a"
CELL = "mid1/gap0/T1/R4"


@pytest.fixture(autouse=True)
def _stubs(tmp_path: Path, monkeypatch) -> None:
    install_stubs(tmp_path, monkeypatch)


def args(tmp_path: Path, **kw) -> argparse.Namespace:
    return argparse.Namespace(
        **{
            "campaign_dir": str(tmp_path / "camp"),
            "arm": ARM,
            "sigma_tol": 0.10,
            "check_sha": False,
            **kw,
        }
    )


def ctx(tmp_path: Path) -> object:
    return vm.VCtx(out=str(tmp_path / "out"), uid=1000)


def artifact(tmp_path: Path, **over) -> Path:
    """An artifact written by the real ``save_residual_calibration``, so the fixture cannot drift from the schema."""
    rc = pytest.importorskip("spectramr.infrastructure.calibration.residual_calibration")
    key = rc.CalibrationKey(
        "a" * 64, 35, ("T1",), (4.0,), (2, 5), 4, "whitened", 0.5, "cartesian", (256, 256)
    )
    fields = {
        "key": key,
        "kappa": {CELL: 0.8, "mid1/gap1/T1/R4": 0.0},
        "kappa_joint": {CELL: 0.8},
        "closed_reason": {"mid1/gap1/T1/R4": "nnls_zero"},
        "mu_slope": {CELL: 1.0},
        "sigma_check": {"mid1/T1/R4": 1.02, "mid2/T1/R4": 0.97},
        "slices": {CELL: 120},
        "fit_cond": {"U/T1/R4": 226.0},
        "fit_residual": {"U/T1/R4": 0.001},
        "kappa_se": {CELL: 0.02},
        "kappa_se_joint": {CELL: 0.02},
        "max_rel_se": 0.1,
        "jackknife_groups": 12,
        "grouping_unit": "subject",
        "min_cell_slices": 20,
        "calibration_index_path": "idx.json",
        **over,
    }
    path = tmp_path / "camp" / ARM / "checkpoints" / f"best.pt{vs.ARTIFACT_SUFFIX}"
    path.parent.mkdir(parents=True, exist_ok=True)
    rc.save_residual_calibration(rc.ResidualCalibration(**fields), path)
    return path


def names(items) -> dict[str, object]:
    return {i.name: i for i in items}


def test_a_good_artifact_passes_every_check(tmp_path: Path) -> None:
    artifact(tmp_path)
    got = names(vs.calibration(ctx(tmp_path), args(tmp_path)))
    assert {i.verdict for i in got.values()} == {vm.PASS}
    assert "1 open, 1 closed (mid1/gap1/T1/R4: nnls_zero)" in got["calib/cells"].detail
    assert (
        "max cond(U) 226" in got["calib/cond"].detail
        and "12 subject group(s)" in got["calib/jackknife"].detail
    )


@pytest.mark.parametrize(
    ("over", "item"),
    [
        ({"jackknife_groups": 6}, "calib/jackknife"),
        ({"sigma_check": {"mid1/T1/R4": 1.3}}, "calib/sigma"),
        ({"kappa_se": {CELL: 0.5}}, "calib/rel_se"),
        ({"kappa": {CELL: 0.0}, "closed_reason": {CELL: "kappa_uncertain"}}, "calib/cells"),
    ],
)
def test_each_calibration_violation_fails_its_own_item(tmp_path: Path, over, item) -> None:
    artifact(tmp_path, **over)
    got = names(vs.calibration(ctx(tmp_path), args(tmp_path)))
    assert got[item].verdict == vm.FAIL
    assert [k for k, i in got.items() if i.verdict == vm.FAIL] == [item]


def test_an_artifact_from_another_code_version_or_with_other_fields_fails(tmp_path: Path) -> None:
    path = artifact(tmp_path)
    doc = json.loads(path.read_text())
    write_json(path, {**doc, "version": 3})
    assert "version 3" in vs.calibration(ctx(tmp_path), args(tmp_path))[0].detail
    write_json(path, {k: v for k, v in doc.items() if k != "kappa_se"})
    (item,) = vs.calibration(ctx(tmp_path), args(tmp_path))
    assert item.verdict == vm.FAIL and "kappa_se" in item.detail


def test_a_checkpoint_newer_than_its_calibration_is_stale(tmp_path: Path) -> None:
    path = artifact(tmp_path)
    ckpt = path.with_name("best.pt")
    ckpt.write_text("w")
    os.utime(path, (1_000, 1_000))
    fresh = names(vs.calibration(ctx(tmp_path), args(tmp_path)))["calib/fresh"]
    assert fresh.verdict == vm.FAIL and "newer" in fresh.detail


def test_no_artifact_is_missing(tmp_path: Path) -> None:
    (item,) = vs.calibration(ctx(tmp_path), args(tmp_path))
    assert item.verdict == vm.MISSING and "stage-a-calibrate" in item.next


def good_eval(**over) -> dict:
    doc = {vs.COMPOSITE_NAME: 0.05}
    for r in vs.RINGS:
        doc |= {
            f"ring_spread_ratio_{r}": 1.05,
            f"ring_coherence_gap_{r}": -0.01,
            f"ring_heldout_slope_{r}_unmeasured": 1.01,
        }
    return doc | over


def put_eval(tmp_path: Path, doc: dict) -> None:
    p = tmp_path / "camp" / ARM / "inference" / "override_h" / "final_eval.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc))


def test_a_validation_pass_inside_every_falsifier_passes(tmp_path: Path) -> None:
    put_eval(tmp_path, good_eval())
    items = vs.validation(ctx(tmp_path), args(tmp_path))
    assert len(items) == 1 + 3 * 3 and {i.verdict for i in items} == {vm.PASS}


@pytest.mark.parametrize(
    ("over", "item"),
    [
        ({"ring_spread_ratio_mid2": 1.4}, "valid/ring_spread_ratio_mid2"),
        ({"ring_spread_ratio_high": 0.7}, "valid/ring_spread_ratio_high"),
        ({"ring_coherence_gap_mid1": -0.08}, "valid/ring_coherence_gap_mid1"),
        ({"ring_coherence_gap_mid1": float("nan")}, "valid/ring_coherence_gap_mid1"),
        ({"ring_heldout_slope_mid1_unmeasured": 1.07}, "valid/ring_heldout_slope_mid1_unmeasured"),
        ({vs.COMPOSITE_NAME: float("nan")}, "valid/spread_dev"),
        ({vs.COMPOSITE_NAME: 0.4}, "valid/spread_dev"),
    ],
)
def test_each_planted_falsifier_turns_exactly_its_item_red(tmp_path: Path, over, item) -> None:
    put_eval(tmp_path, good_eval(**over))
    got = names(vs.validation(ctx(tmp_path), args(tmp_path)))
    assert [k for k, i in got.items() if i.verdict == vm.FAIL] == [item]


def test_a_validation_without_the_judge_columns_is_missing(tmp_path: Path) -> None:
    put_eval(tmp_path, {"psnr": 30.0})
    assert vs.validation(ctx(tmp_path), args(tmp_path))[0].verdict == vm.MISSING
    put_eval(tmp_path, {vs.COMPOSITE_NAME: 0.05})
    assert vm.MISSING in {i.verdict for i in vs.validation(ctx(tmp_path), args(tmp_path))}


def test_the_copied_constants_and_field_list_still_match_the_source() -> None:
    rc = pytest.importorskip("spectramr.infrastructure.calibration.residual_calibration")
    judge = pytest.importorskip("spectramr.core.metrics.heldout_sampler_judge")
    kinds = pytest.importorskip("spectramr.core.metrics.heldout_sampler_judge_kinds")
    assert vs.SPREAD_BAND == kinds.SPREAD_BAND and vs.SLOPE_TOLERANCE == kinds.SLOPE_TOLERANCE
    assert vs.COMPOSITE_NAME == judge.COMPOSITE_NAME
    assert vs.ARTIFACT_VERSION == rc.ARTIFACT_VERSION and vs.ARTIFACT_SUFFIX == rc.ARTIFACT_SUFFIX
    assert {f.name for f in dataclasses.fields(rc.ResidualCalibration)} | {"version"} == vs.FIELDS
    assert vs.MIN_GROUPS == rc.MIN_JACKKNIFE_GROUPS
