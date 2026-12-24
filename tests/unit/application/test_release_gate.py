"""SPEC-LIFECYCLE-001 X9: the release gate."""

import dataclasses
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from spectramr.application.release_gate import (
    RELEASE_BLOCKED_EXIT,
    RELEASE_REPORT_PATHS,
    RELEASE_ROW_NAMES,
    RELEASE_SPECS,
    ReportSpec,
    release_exit_code,
    release_rows,
)
from spectramr.application.verify_run_checks import Row, Status


def _campaign(root: Path, *, omit: str | None = None) -> Path:
    for name, rel in RELEASE_REPORT_PATHS.items():
        if name != omit:
            (root / rel).write_text("{}")
    return root


def _row(rows: list[Row], name: str) -> Row:
    return next(r for r in rows if r.check == name)


def test_the_row_names_are_the_eight_required_reports_and_each_has_a_path() -> None:
    assert len(RELEASE_ROW_NAMES) == len(set(RELEASE_ROW_NAMES)) == 8
    assert set(RELEASE_REPORT_PATHS) == set(RELEASE_ROW_NAMES)


def test_a_report_spec_is_frozen_and_carries_name_path_and_row_fn() -> None:
    spec = ReportSpec("x", "x.json", lambda p: Row("x", "s", 1, 1, Status.PASS, str(p)))
    assert [f.name for f in dataclasses.fields(spec)] == ["name", "path", "row_fn"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.name = "y"  # type: ignore[misc]
    assert RELEASE_BLOCKED_EXIT == 2


def test_the_gate_is_unattached_from_campaign_evaluate() -> None:
    code = (
        "import sys, spectramr.cli.commands.campaign_evaluate as c;"
        "print('spectramr.application.release_gate' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "False"


# Re-pointed on purpose: the 2026-11-29 ruling makes an absent report a visible SKIP, not a FAIL.
@pytest.mark.parametrize("missing", RELEASE_ROW_NAMES)
def test_each_report_missing_in_turn_is_a_visible_skip_that_does_not_block(
    tmp_path: Path, missing: str
) -> None:
    rows = release_rows(_campaign(tmp_path, omit=missing))
    row = _row(rows, missing)
    assert row.status is Status.SKIP and RELEASE_REPORT_PATHS[missing] in row.reason
    assert release_exit_code(rows) == 0


def test_a_fail_row_blocks() -> None:
    assert release_exit_code([Row("r", "s", 1, 0, Status.FAIL, "p")]) == RELEASE_BLOCKED_EXIT


def test_an_unverified_row_blocks() -> None:
    rows = [Row("r", "s", 1, None, Status.UNVERIFIED, "p")]
    assert release_exit_code(rows) == RELEASE_BLOCKED_EXIT


def test_a_complete_passing_set_does_not_block() -> None:
    rows = [Row("r", "s", 1, 1, Status.PASS, "p")]
    assert release_exit_code(rows) == 0


def test_a_required_t2_5_witness_with_no_probe_artifact_is_unverified(tmp_path: Path) -> None:
    root = _campaign(tmp_path)
    (root / RELEASE_REPORT_PATHS["required_witnesses"]).write_text(
        json.dumps({"required": [{"name": "mechanism_fires", "tier": "2.5"}], "verdicts": []})
    )
    row = _row(release_rows(root), "required_witnesses")
    assert row.status is Status.UNVERIFIED


def test_a_card_built_from_a_defaulted_manifest_fails_its_row(tmp_path: Path) -> None:
    root = _campaign(tmp_path)
    (root / RELEASE_REPORT_PATHS["model_card"]).write_text(
        json.dumps({"manifest": {"data": {"prior_hash": "defaulted"}}})
    )
    assert _row(release_rows(root), "model_card").status is Status.FAIL


def test_every_row_cites_its_source_artifact_path_and_sha256(tmp_path: Path) -> None:
    rows = release_rows(_campaign(tmp_path))
    assert {r.check for r in rows} == set(RELEASE_ROW_NAMES)
    for row in rows:
        assert re.search(r"#sha256=[0-9a-f]{64}$", row.source), row
        assert RELEASE_REPORT_PATHS[row.check] in row.source


_UNPROBED = {"value": None, "reason": "not probed"}


def _bench_json(**override: object) -> str:
    good = {
        "runtime": "ort", "device": "cpu", "engine_hash": "h", "latency_p50_ms": 1.0,
        "latency_p95_ms": 2.0, "latency_mean_ms": 1.2, "peak_memory_mb": 10.0,
        "power_mean_w": 5.0, "power_peak_w": 7.0, "power_unavailable_reason": None,
        "psnr_db_by_site": {"unassigned": 80.0},
        "capabilities": dict.fromkeys(("selinux_mode", "perf_event_paranoid", "rapl", "nvml", "papi", "papi_version", "num_hw_counters"), _UNPROBED) | {"papi_events": {}},
        "event_plan": {"requested": [], "passes": [], "refused": {}, "max_passes": 4,
                       "single_run": False},
    }  # fmt: skip
    return json.dumps({**good, **override})


def test_the_bench_row_reads_a_valid_report_as_info_with_its_sha(tmp_path: Path) -> None:
    from spectramr.application.release_gate import bench_row

    (tmp_path / RELEASE_REPORT_PATHS["bench"]).write_text(_bench_json())
    row = bench_row(tmp_path)
    assert row.status is Status.INFO and row.observed["power_peak_w"] == 7.0
    assert re.search(r"#sha256=[0-9a-f]{64}$", row.source)


def test_the_bench_row_skips_with_a_visible_note_on_null_power(tmp_path: Path) -> None:
    from spectramr.application.release_gate import bench_row

    null = {"power_mean_w": None, "power_peak_w": None, "power_unavailable_reason": "no RAPL here"}
    (tmp_path / RELEASE_REPORT_PATHS["bench"]).write_text(_bench_json(**null))
    row = bench_row(tmp_path)
    assert row.status is Status.SKIP
    assert "power_mean_w" in row.reason and "no RAPL here" in row.reason
    assert re.search(r"#sha256=[0-9a-f]{64}$", row.source)


def test_the_bench_row_skips_with_a_note_when_the_report_is_absent(tmp_path: Path) -> None:
    from spectramr.application.release_gate import bench_row

    row = bench_row(tmp_path)
    assert row.status is Status.SKIP and "bench_report.json" in row.reason


@pytest.mark.parametrize("text", ["{}", "{not json"])
def test_the_bench_row_skips_with_a_named_problem_on_a_malformed_report(
    tmp_path: Path, text: str
) -> None:
    from spectramr.application.release_gate import bench_row

    # Rewritten on purpose: a malformed report was a FAIL, the ruling is a visible SKIP.
    (tmp_path / RELEASE_REPORT_PATHS["bench"]).write_text(text)
    row = bench_row(tmp_path)
    assert row.status is Status.SKIP and "malformed bench_report.json" in row.reason
    assert ("runtime" in row.reason) or ("JSON" in row.reason)


def test_the_forgetting_entry_is_the_forgetting_row_over_the_file_evaluate_writes() -> None:
    from spectramr.application.forgetting_gate import forgetting_row
    from spectramr.infrastructure.reporting.forgetting_matrix import FORGETTING_FILE

    spec = next(s for s in RELEASE_SPECS if s.name == "forgetting")
    assert spec.row_fn is forgetting_row and spec.path == FORGETTING_FILE


def test_the_consolidation_entry_is_the_consolidation_row() -> None:
    from spectramr.application.consolidation_gate import consolidation_row

    assert next(s for s in RELEASE_SPECS if s.name == "consolidation").row_fn is consolidation_row
