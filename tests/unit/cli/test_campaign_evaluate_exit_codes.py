"""SPEC-LIFECYCLE-001 X9: ``campaign evaluate`` exit codes and the release-gate rows."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import pytest

from spectramr.cli.commands.campaign_evaluate import attach_subparsers, campaign_evaluate


def _patch(monkeypatch: pytest.MonkeyPatch, *, evaluate) -> None:
    import spectramr.infrastructure.orchestration.campaign_evaluator as ev
    import spectramr.infrastructure.orchestration.campaign_state as st
    import spectramr.infrastructure.reporting.dashboard.campaign as dash

    monkeypatch.setattr(
        st.CampaignState, "load", staticmethod(lambda p: SimpleNamespace(campaign_config_path=None))
    )
    monkeypatch.setattr(
        ev,
        "CampaignEvaluator",
        lambda **kw: SimpleNamespace(evaluate=evaluate),
    )
    monkeypatch.setattr(dash, "build_campaign_report", lambda d: {"index": "x"})


def _args(tmp: Path) -> argparse.Namespace:
    return argparse.Namespace(campaign_dir=tmp, latex=False)


def test_returns_zero_whatever_the_report_says(monkeypatch, tmp_path) -> None:
    report = SimpleNamespace(summary="every arm failed", leaderboard=None)
    _patch(monkeypatch, evaluate=lambda state, campaign=None: report)
    assert campaign_evaluate(_args(tmp_path)) == 0


def test_returns_one_only_when_an_exception_escapes(monkeypatch, tmp_path) -> None:
    def boom(state, campaign=None):
        raise RuntimeError("x")

    _patch(monkeypatch, evaluate=boom)
    assert campaign_evaluate(_args(tmp_path)) == 1


def _evaluate_options() -> set[str]:
    root = argparse.ArgumentParser()
    attach_subparsers(root.add_subparsers())
    sub = next(a for a in root._actions if isinstance(a, argparse._SubParsersAction))
    return {o for a in sub.choices["evaluate"]._actions for o in a.option_strings}


def test_campaign_evaluate_offers_a_release_flag() -> None:
    assert "--release" in _evaluate_options()


def test_the_bench_row_is_always_read_into_the_report_and_printed(
    monkeypatch, tmp_path, capsys
) -> None:
    # SPEC-LIFECYCLE-001 X9: absent or malformed report -> visible SKIP with a note (malformed was FAIL, changed on purpose).
    report = SimpleNamespace(summary="ok", leaderboard=None, bench=None)
    _patch(monkeypatch, evaluate=lambda state, campaign=None: report)
    assert campaign_evaluate(_args(tmp_path)) == 0
    assert report.bench.check == "bench" and report.bench.status.value == "skip"
    assert "bench: skip" in capsys.readouterr().out
    (tmp_path / "bench_report.json").write_text("{}")
    assert campaign_evaluate(_args(tmp_path)) == 0
    assert report.bench.status.value == "skip" and "malformed" in report.bench.reason
    assert "malformed bench_report.json" in capsys.readouterr().out


def test_the_null_power_note_reaches_the_printed_row_and_the_json(
    monkeypatch, tmp_path, capsys
) -> None:
    import json

    from spectramr.infrastructure.orchestration.campaign_evaluator import CampaignReport

    report = CampaignReport(campaign_name="c")
    _patch(monkeypatch, evaluate=lambda state, campaign=None: report)
    # fmt: off
    (tmp_path / "bench_report.json").write_text(
        json.dumps(
            {
                "runtime": "ort", "device": "cpu", "engine_hash": "h", "latency_p50_ms": 1.0,
                "latency_p95_ms": 2.0, "latency_mean_ms": 1.2, "peak_memory_mb": 1.0,
                "power_mean_w": None, "power_peak_w": None,
                "power_unavailable_reason": "RAPL not readable", "psnr_db_by_site": {"s": 1.0},
                "capabilities": {k: {"value": None, "reason": "not probed"} for k in (
                    "selinux_mode", "perf_event_paranoid", "rapl", "nvml", "papi",
                    "papi_version", "num_hw_counters")} | {"papi_events": {}},
                "event_plan": {"requested": [], "passes": [], "refused": {}, "max_passes": 4,
                               "single_run": False},
            }
        )
    )
    # fmt: on
    assert campaign_evaluate(_args(tmp_path)) == 0
    assert "bench: skip" in capsys.readouterr().out and "RAPL not readable" in report.bench.reason
    assert "RAPL not readable" in report.to_dict()["bench"]["reason"]


def test_release_prints_every_row_and_blocks_only_on_fail(monkeypatch, tmp_path, capsys) -> None:
    report = SimpleNamespace(summary="ok", leaderboard=None, bench=None)
    _patch(monkeypatch, evaluate=lambda state, campaign=None: report)
    args = _args(tmp_path)
    args.release = True
    assert campaign_evaluate(args) == 0  # every report absent: SKIP rows alone do not block
    out = capsys.readouterr().out
    assert "consolidation: skip" in out and "model_card: skip" in out
    (tmp_path / "model_card.json").write_text('{"manifest": {"data": {"prior_hash": "defaulted"}}}')
    assert campaign_evaluate(args) == 2
    assert "model_card: fail" in capsys.readouterr().out
