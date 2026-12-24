"""SPEC-LIFECYCLE-001 F5/F12: forgetting matrix and source-retention verdicts over a synthetic table."""

import pathlib

import pytest
from pydantic import ValidationError

import spectramr.infrastructure.orchestration.campaign_evaluator as evaluator
from spectramr.config.schemas.campaign_declared import SourceRetentionSchema
from spectramr.infrastructure.reporting.forgetting_matrix import (
    FORGETTING_FILE,
    ForgettingMatrix,
    ForgettingRow,
    PairScores,
    build_forgetting_report,
    forgetting_findings,
    load_forgetting_matrix,
    signed_change,
    write_forgetting_report,
)

pytestmark = pytest.mark.unit

RET = SourceRetentionSchema(metrics=["psnr"], max_drop=0.5)
EVALUATOR = pathlib.Path(evaluator.__file__)
EVALUATOR_LOC_TODAY = 1157  # the size before the forgetting delegation, with the 5-line consolidation delegation


def _matrix(cells, columns=("t1", "t3")):
    return ForgettingMatrix(
        metric="psnr",
        source_split="val",
        columns=columns,
        rows=(ForgettingRow(checkpoint="adapted", stage="adapt", cells=cells),),
    )


def test_the_matrix_is_frozen_and_rows_are_adapt_stage_only():
    m = _matrix({"t1": -0.1, "t3": 0.0})
    with pytest.raises(ValidationError):
        m.metric = "ssim"
    with pytest.raises(ValidationError):
        ForgettingRow(checkpoint="c", stage="pretrain", cells={})
    assert FORGETTING_FILE == "forgetting_matrix.json"


def test_a_missing_matrix_file_is_an_error_never_a_soft_skip(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_forgetting_matrix(tmp_path)


def test_one_cell_above_max_drop_is_red():
    findings = forgetting_findings(_matrix({"t1": -0.9, "t3": -0.1}), RET)
    assert [(f.column, f.kind) for f in findings] == [("t1", "above_max_drop")]


def test_a_missing_source_column_is_red():
    findings = forgetting_findings(_matrix({"t1": 0.0}), RET)
    assert [(f.column, f.kind) for f in findings] == [("t3", "missing_cell")]


def test_a_matrix_within_tolerance_is_green():
    assert forgetting_findings(_matrix({"t1": -0.5, "t3": 0.2}), RET) == []


def test_campaign_evaluate_produces_the_matrix_through_a_delegation_of_about_ten_lines():
    lines = EVALUATOR.read_text().splitlines()
    mine = [ln for ln in lines if "forgetting" in ln.lower()]
    assert any("emit_forgetting_matrix" in ln for ln in mine)
    assert len(mine) <= 10 and len(lines) <= EVALUATOR_LOC_TODAY + 10


def test_signed_change_is_negative_when_the_adapted_arm_is_worse_in_either_direction():
    assert signed_change("psnr", 30.0, 29.0) == -1.0
    assert signed_change("lpips", 0.1, 0.3) < 0


def test_the_verdict_compares_to_the_parent_with_the_registry_direction(tmp_path):
    pairs = [
        PairScores("a_ok", "src", {"psnr": {"all": (30.0, 29.8), "t1": (30.0, 29.9)}}),
        PairScores("a_bad", "src", {"psnr": {"all": (30.0, 29.0), "t1": (30.0, 28.0)}}),
        PairScores("a_none", None, {}, {"psnr": {"all": "parent outside the campaign"}}),
    ]
    report = build_forgetting_report(pairs, RET, "val")
    status = {r.checkpoint: (r.status, r.drop) for r in report.retention}
    assert status["a_ok"][0] == "PASS" and status["a_bad"] == ("FAIL", 1.0)
    assert status["a_none"][0] == "UNVERIFIED" and report.retention[2].reason
    matrix = report.matrices[0]
    assert matrix.columns == ("all", "t1")
    assert matrix.rows[1].cells["t1"] == -2.0
    path = write_forgetting_report(tmp_path, report)
    assert path.name == FORGETTING_FILE
    assert load_forgetting_matrix(tmp_path) == report
