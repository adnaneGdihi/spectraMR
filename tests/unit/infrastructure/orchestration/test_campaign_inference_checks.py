"""Eligibility helpers of ``campaign infer`` behave the same in their own module."""

from __future__ import annotations

import json

from spectramr.infrastructure.orchestration.campaign_inference_checks import (
    _resolve_config,
    _scored_manifest,
    _unfinished,
)


def test_resolve_config_falls_back_to_tail_under_base(tmp_path):
    local = tmp_path / "experiments" / "a" / "arm.yaml"
    local.parent.mkdir(parents=True)
    local.write_text("x: 1\n")
    assert _resolve_config("/cluster/experiments/a/arm.yaml", tmp_path) == str(local)
    assert _resolve_config("/cluster/elsewhere/arm.yaml", tmp_path) is None


def test_scored_manifest_reads_test_metrics(tmp_path):
    assert _scored_manifest(tmp_path) is None
    (tmp_path / "test_metrics.json").write_text(json.dumps({"manifest": "m.txt"}))
    assert _scored_manifest(tmp_path) == "m.txt"


def test_unfinished_uses_run_summary_for_running_arms(tmp_path):
    assert _unfinished("completed", tmp_path) is None
    assert "not completed" in _unfinished("failed", tmp_path)
    assert "missing" in _unfinished("running", tmp_path)
    (tmp_path / "run_summary.json").write_text(json.dumps({"success": True}))
    assert _unfinished("running", tmp_path) is None


def test_summary_reports_finished():
    from spectramr.infrastructure.orchestration.campaign_inference_checks import (
        summary_reports_finished,
    )

    assert summary_reports_finished({"success": True})
    assert not summary_reports_finished({"success": True, "wall_clock_yield": True})
    assert not summary_reports_finished({"success": "yes"})
    assert not summary_reports_finished(None)
    assert not summary_reports_finished([])
