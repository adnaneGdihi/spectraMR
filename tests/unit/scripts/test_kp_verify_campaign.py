"""Tests for ``verify_campaign.py`` and ``verify_runs.py``: per-arm progress, selector, checkpoints, failures and seed spread."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import pytest
import yaml

from tests.unit.scripts.kp_verify_helpers import install_stubs, load, sacct_line, write_json

vm, vc, vr = load("verify_model"), load("verify_campaign"), load("verify_runs")
SEL = "val_heldout_slope_dev_unmeasured_mean"
HOUR = 3600


@pytest.fixture(autouse=True)
def _stubs(tmp_path: Path, monkeypatch) -> None:
    install_stubs(tmp_path, monkeypatch)


def ctx(tmp_path: Path, now: float | None = None) -> object:
    return vm.VCtx(out=str(tmp_path / "out"), repo=str(tmp_path), uid=1000, now=now or time.time())


def args(target: str, **kw) -> argparse.Namespace:
    return argparse.Namespace(
        **{"target": target, "stall_hours": 6.0, "dispatch_report": None, **kw}
    )


def make_run(
    root: Path,
    arm: str,
    series: dict[int, float | str],
    *,
    success=None,
    best=True,
    test=False,
    it=None,
    max_it=100,
    age_h=0.0,
    extra="",
) -> Path:
    run = root / arm
    (run / "logs").mkdir(parents=True)
    rows = "".join(f"{s},{v}{extra and ',' + extra}\n" for s, v in series.items())
    (run / "logs" / "validation_metrics.csv").write_text(
        f"step,{SEL}{',ring_coherence_gap_mid1' if extra else ''}\n{rows}"
    )
    (run / "logs" / "training_metrics.csv").write_text(
        f"iteration,loss\n1,1.0\n{it or max(series, default=1)},0.5\n"
    )
    write_json(
        run / "resolved_config.json",
        {
            "training": {"max_iterations": max_it},
            "_declared": {"training": {"max_iterations": 999}},
        },
    )
    if success is not None:
        write_json(
            run / "run_summary.json",
            {"success": success, "error_type": "" if success else "RuntimeError"},
        )
    if best:
        (run / "checkpoints/deepspeed/generator/best").mkdir(parents=True)
        (run / "checkpoints/deepspeed/generator/best/mp_rank_00_model_states.pt").write_text("x")
    if test:
        write_json(run / "test_metrics.json", {"n": 1})
    old = time.time() - age_h * HOUR
    for p in [
        run / "logs" / "validation_metrics.csv",
        run / "logs" / "training_metrics.csv",
        run / "checkpoints",
        run / "checkpoints/deepspeed/generator/best",
    ]:
        if p.exists():
            os.utime(p, (old, old))
    return run


def item(items, arm: str):
    return next(i for i in items if i.name == f"campaign/{arm}")


def test_a_finished_run_with_checkpoint_and_test_metrics_passes_and_shows_selector_latest_and_best(
    tmp_path: Path,
) -> None:
    make_run(tmp_path, "a", {10: 0.5, 20: 0.2, 30: 0.3}, success=True, test=True, it=100)
    it = item(vc.campaign(ctx(tmp_path), args(str(tmp_path))), "a")
    assert (
        it.verdict == vm.PASS
        and "iter 100/100" in it.detail
        and "latest 0.3 best 0.2" in it.detail
        and SEL in it.detail
    )


def test_max_iterations_is_the_resolved_value_not_the_declared_one(tmp_path: Path) -> None:
    run = vr.read_run("a", make_run(tmp_path, "a", {10: 0.5}, max_it=100))
    assert run.max_iter == 100


def test_a_finished_run_without_test_metrics_or_best_checkpoint_fails(tmp_path: Path) -> None:
    make_run(tmp_path, "a", {10: 0.5}, success=True, test=False, best=False)
    it = item(vc.campaign(ctx(tmp_path), args(str(tmp_path))), "a")
    assert it.verdict == vm.FAIL and "no best checkpoint and no test_metrics.json" in it.detail


def test_nan_in_the_selector_fails_but_nan_in_a_judge_column_does_not(tmp_path: Path) -> None:
    make_run(tmp_path, "bad", {10: "nan"}, age_h=0.1)
    make_run(tmp_path, "ok", {10: 0.4}, age_h=0.1, extra="nan")
    items = vc.campaign(ctx(tmp_path), args(str(tmp_path)))
    assert item(items, "bad").verdict == vm.FAIL and "NaN/inf" in item(items, "bad").detail
    assert (
        item(items, "ok").verdict == vm.RUNNING
        and "NaN in 1 other column" in item(items, "ok").detail
    )


def test_a_run_with_no_new_file_for_hours_and_no_job_is_stalled_unless_a_task_is_running(
    tmp_path: Path, monkeypatch
) -> None:
    make_run(tmp_path, "a", {10: 0.5}, age_h=12)
    assert item(vc.campaign(ctx(tmp_path), args(str(tmp_path))), "a").verdict == vm.FAIL
    assert "stalled" in item(vc.campaign(ctx(tmp_path), args(str(tmp_path))), "a").detail
    write_json(
        tmp_path / "campaign_state.json",
        {"experiments": [{"name": "a", "slurm_job_id": 900, "array_task_id": 1}]},
    )
    install_stubs(tmp_path, monkeypatch, sacct_line("900_1", "k", "RUNNING"))
    assert item(vc.campaign(ctx(tmp_path), args(str(tmp_path))), "a").verdict == vm.RUNNING
    install_stubs(tmp_path, monkeypatch, sacct_line("900_[0-3]", "k", "PENDING"))
    assert item(vc.campaign(ctx(tmp_path), args(str(tmp_path))), "a").verdict == vm.RUNNING
    install_stubs(tmp_path, monkeypatch, sacct_line("900_[4-9]", "k", "PENDING"))
    assert item(vc.campaign(ctx(tmp_path), args(str(tmp_path))), "a").verdict == vm.FAIL


def test_a_crashed_run_names_the_error_type(tmp_path: Path) -> None:
    make_run(tmp_path, "a", {10: 0.5}, success=False)
    it = item(vc.campaign(ctx(tmp_path), args(str(tmp_path))), "a")
    assert it.verdict == vm.FAIL and "crashed: RuntimeError" in it.detail


def report(path: Path, rows: list[tuple[str, str]]) -> str:
    write_json(
        path, {"latest_per_arm": [{"experiment": a, "family": f, "detail": "d"} for a, f in rows]}
    )
    return str(path)


def test_failure_families_separate_what_a_resubmission_fixes_from_what_needs_a_change(
    tmp_path: Path,
) -> None:
    make_run(tmp_path, "oom", {10: 0.5}, age_h=0.1)
    make_run(tmp_path, "wall", {10: 0.5}, age_h=0.1)
    rep = report(tmp_path / "rep.json", [("oom", "cuda_oom"), ("wall", "time_limit")])
    items = vc.campaign(ctx(tmp_path), args(str(tmp_path), dispatch_report=rep))
    assert (
        "failure family cuda_oom" in item(items, "oom").detail
        and "needs a code or YAML change first" in item(items, "oom").detail
    )
    assert "a resubmission fixes this" in item(items, "wall").detail
    assert "--only wall --resume --dry-run" in item(items, "wall").next


def test_a_live_parse_of_the_dispatch_directory_names_the_family(tmp_path: Path) -> None:
    make_run(tmp_path, "arm_x", {10: 0.5}, age_h=0.1)
    d = tmp_path / "dispatch"
    d.mkdir()
    (d / "slurm_77_0.out").write_text(
        "[manifest_dispatch] task 0: experiments/arm_x.yaml\nEnd: Mon Jan  1 00:00:00 2026  (task 0 exit 1)\n"
    )
    (d / "slurm_77_0.err").write_text(
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB\n"
    )
    it = item(vc.campaign(ctx(tmp_path), args(str(tmp_path))), "arm_x")
    assert it.verdict == vm.FAIL and "cuda_oom" in it.detail


def test_a_missing_run_directory_is_missing_or_pending_when_its_task_is_queued(
    tmp_path: Path, monkeypatch
) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "output_dir": str(tmp_path / "res"),
                "experiments": [{"name": "a", "config": "x/a.yaml"}],
            }
        )
    )
    assert item(vc.campaign(ctx(tmp_path), args(str(cfg))), "a").verdict == vm.MISSING
    (tmp_path / "res").mkdir()
    write_json(
        tmp_path / "res" / "campaign_state.json",
        {"experiments": [{"name": "a", "slurm_job_id": 5, "array_task_id": 0}]},
    )
    install_stubs(tmp_path, monkeypatch, sacct_line("5_[0-2]", "k", "PENDING"))
    assert item(vc.campaign(ctx(tmp_path), args(str(cfg))), "a").verdict == vm.PENDING


def test_seed_spread_uses_the_last_pass_every_seed_reached_and_keeps_lr_copies_apart(
    tmp_path: Path,
) -> None:
    make_run(tmp_path, "c0", {10: 0.5, 20: 0.4, 30: 0.3}, age_h=0.1)
    make_run(tmp_path, "c0_seed43", {10: 0.6, 20: 0.5}, age_h=0.1)
    make_run(tmp_path, "c0_seed44", {10: 0.7, 20: 0.6}, age_h=0.1)
    make_run(tmp_path, "c0_lr3e4", {10: 0.1}, age_h=0.1)
    make_run(tmp_path, "c0_lr3e4_seed43", {10: 0.2}, age_h=0.1)
    items = {i.name: i for i in vc.campaign(ctx(tmp_path), args(str(tmp_path)))}
    base = items["seeds/c0"]
    assert (
        base.verdict == vm.PASS
        and "n=3 at step 20" in base.detail
        and "mean 0.5" in base.detail
        and "sample std 0.1" in base.detail
    )
    assert "seeds/c0_lr3e4" in items and "n=2 at step 10" in items["seeds/c0_lr3e4"].detail


def test_seed_spread_is_pending_until_every_replicate_has_a_pass() -> None:
    a, b = (
        vr.Run("x", Path("."), exists=True, series={1: 0.1}),
        vr.Run("x_seed43", Path("."), exists=True),
    )
    (item_,) = vc.seed_spread([a, b])
    assert item_.verdict == vm.PENDING


def test_the_training_csv_is_read_from_its_tail_only(tmp_path: Path) -> None:
    p = tmp_path / "t.csv"
    p.write_text(
        "iteration,loss\n" + "".join(f"{i},0.1\n" for i in range(1, 30000)) + "30000,0.2\n"
    )
    assert vr.last_row(p) == {"iteration": "30000", "loss": "0.2"}
    assert vr.last_row(tmp_path / "none.csv") == {}


def test_an_unreadable_queue_makes_unfinished_arms_missing_not_stalled(
    tmp_path: Path, monkeypatch
) -> None:
    make_run(tmp_path, "a", {10: 0.5}, age_h=12)
    write_json(
        tmp_path / "campaign_state.json",
        {"experiments": [{"name": "a", "slurm_job_id": 900, "array_task_id": 1}]},
    )
    stub = install_stubs(tmp_path, monkeypatch)
    (stub / "sacct.fail").write_text("sacct: error: Connection refused\n")
    it = item(vc.campaign(ctx(tmp_path), args(str(tmp_path))), "a")
    assert it.verdict == vm.MISSING and "queue state unreadable" in it.detail
