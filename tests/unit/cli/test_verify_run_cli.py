"""``spectramr verify-run`` end to end through the real argparse entry point."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from spectramr.cli.app import main
from tests.fixtures.verify_run_dirs import clean_parts, clean_run, write_run


def test_clean_run_exits_0_with_table(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    assert main(["verify-run", str(clean_run(tmp_path / "run"))]) == 0
    out = capsys.readouterr().out
    assert "model_class" in out and out.rstrip().splitlines()[-1].startswith("exit 0")


def test_swapped_model_exits_1_as_json(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    facts, trace, prov = clean_parts()
    trace["train"]["models"]["generator"]["class"] = "spectramr.models.swapped.Other"
    run = write_run(tmp_path / "run", facts, trace, prov)
    assert main(["verify-run", str(run), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    failed = [r for r in payload["rows"] if r["status"] == "fail"]
    assert [r["check"] for r in failed] == ["model_class"]


def test_no_trace_exits_2(tmp_path: Path) -> None:
    facts, _trace, prov = clean_parts()
    assert main(["verify-run", str(write_run(tmp_path / "run", facts, None, prov))]) == 2


def test_strict_fails_a_partial_plan_and_json_keeps_the_notice_off_stdout(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    run = str(clean_run(tmp_path / "run"))
    for flags, code in (([], 0), (["--strict"], 2)):
        assert main(["verify-run", run, "--json", *flags]) == code
        captured = capsys.readouterr()
        assert json.loads(captured.out)["plan_verdict"] == "partial"
        assert "PLAN.bend PARTIAL" in captured.err
