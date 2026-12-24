"""The ``forgetting`` release-gate row (SPEC-LIFECYCLE-001 F5, G9)."""

import pytest

from spectramr.application.forgetting_gate import forgetting_row
from spectramr.application.verify_run_checks import Status
from spectramr.config.schemas.campaign_declared import SourceRetentionSchema
from spectramr.infrastructure.reporting.forgetting_matrix import (
    PairScores,
    build_forgetting_report,
    write_forgetting_report,
)

pytestmark = pytest.mark.unit

RET = SourceRetentionSchema(metrics=["psnr"], max_drop=0.5)


def _write(tmp_path, pair):
    write_forgetting_report(tmp_path, build_forgetting_report([pair], RET, "val"))


def test_an_absent_report_skips_visibly(tmp_path):
    row = forgetting_row(tmp_path)
    assert row.status is Status.SKIP and row.reason.startswith("SKIP")


def test_pass_fail_and_unverified(tmp_path):
    _write(tmp_path, PairScores("a", "p", {"psnr": {"all": (30.0, 29.9)}}))
    assert forgetting_row(tmp_path).status is Status.PASS
    _write(tmp_path, PairScores("a", "p", {"psnr": {"all": (30.0, 28.0)}}))
    assert forgetting_row(tmp_path).status is Status.FAIL
    _write(tmp_path, PairScores("a", None, {}, {"psnr": {"all": "no parent"}}))
    assert forgetting_row(tmp_path).status is Status.UNVERIFIED


def test_a_malformed_report_skips_visibly(tmp_path):
    (tmp_path / "forgetting_matrix.json").write_text("{}")
    row = forgetting_row(tmp_path)
    assert row.status is Status.SKIP and "malformed" in row.reason
