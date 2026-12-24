"""Tests for ``verify_preflight.py``: the gate file, the audit count and the seed-spread read."""

from __future__ import annotations

import argparse
from pathlib import Path

from tests.unit.scripts.kp_verify_helpers import (
    REPO,
    install_stubs,
    load,
    sacct_line,
    write_jobs,
    write_json,
    write_log,
)

vm, vp = load("verify_model"), load("verify_preflight")


def ctx(tmp_path: Path) -> object:
    (tmp_path / "out").mkdir(exist_ok=True)
    return vm.VCtx(out=str(tmp_path / "out"), repo=str(REPO), uid=1000)


def ready(tmp_path: Path, sha: str | None = None, count: int | None = None) -> Path:
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    (out / "preflight.ok").write_text((sha or vp.head_sha(str(REPO))) + "\n")
    (out / "preflight_audit.count").write_text(
        f"{vp.expected_arms(str(REPO)) if count is None else count}\n"
    )
    return out


def verdicts(items) -> dict[str, str]:
    return {i.name: i.verdict for i in items}


def test_a_clean_preflight_passes_all_three_items(tmp_path: Path, monkeypatch) -> None:
    install_stubs(tmp_path, monkeypatch)
    ready(tmp_path)
    items = vp.preflight(ctx(tmp_path))
    assert verdicts(items) == {
        "preflight.ok": vm.PASS,
        "audit.count": vm.PASS,
        "audit.failures": vm.PASS,
    }
    assert vm.exit_code(items) == 0


def test_a_gate_file_at_another_commit_fails(tmp_path: Path, monkeypatch) -> None:
    install_stubs(tmp_path, monkeypatch)
    ready(tmp_path, sha="0" * 40)
    items = vp.preflight(ctx(tmp_path))
    ok = items[0]
    assert (
        ok.verdict == vm.FAIL and "0000000000" in ok.detail and ok.next.startswith("$K preflight")
    )


def test_an_audit_count_off_by_one_either_way_fails(tmp_path: Path, monkeypatch) -> None:
    install_stubs(tmp_path, monkeypatch)
    n = vp.expected_arms(str(REPO))
    for wrong in (n - 1, n + 1):
        ready(tmp_path, count=wrong)
        count = vp.preflight(ctx(tmp_path))[1]
        assert count.verdict == vm.FAIL and f"audited {wrong}, expected {n}" in count.detail


def test_the_failures_file_lists_the_arms_and_points_at_the_audit_log(
    tmp_path: Path, monkeypatch
) -> None:
    install_stubs(tmp_path, monkeypatch)
    out = ready(tmp_path)
    (out / "preflight_audit_failures.txt").write_text(
        "experiments/inprogress/a/arm_x.yaml\nexperiments/inprogress/a/arm_y.yaml\n"
    )
    write_jobs(out, [("preflight_audit", "77")])
    failures = vp.preflight(ctx(tmp_path))[2]
    assert (
        failures.verdict == vm.FAIL and "2 arm(s)" in failures.detail and "arm_x" in failures.detail
    )
    assert failures.next.startswith(f"tail -n 40 {out}/preflight_audit_77.log")


def test_an_empty_failures_file_is_not_a_failure(tmp_path: Path, monkeypatch) -> None:
    install_stubs(tmp_path, monkeypatch)
    out = ready(tmp_path)
    (out / "preflight_audit_failures.txt").write_text("")
    assert vp.preflight(ctx(tmp_path))[2].verdict == vm.PASS


def test_nothing_written_yet_is_pending_while_jobs_run_missing_without_jobs_and_fail_when_one_failed(
    tmp_path: Path, monkeypatch
) -> None:
    install_stubs(tmp_path, monkeypatch)
    assert set(verdicts(vp.preflight(ctx(tmp_path))).values()) == {vm.MISSING}
    write_jobs(
        tmp_path / "out",
        [("preflight_smoke", "1"), ("preflight_audit", "2"), ("preflight_gate", "3")],
    )
    install_stubs(
        tmp_path,
        monkeypatch,
        sacct_line("1", "k", "RUNNING")
        + sacct_line("2", "k", "PENDING")
        + sacct_line("3", "k", "PENDING"),
    )
    got = verdicts(vp.preflight(ctx(tmp_path)))
    assert got["preflight.ok"] in (vm.RUNNING, vm.PENDING) and got["audit.count"] == vm.PENDING
    write_log(tmp_path / "out", "preflight_audit", "2", "boom\n")
    install_stubs(
        tmp_path,
        monkeypatch,
        sacct_line("1", "k", "COMPLETED")
        + sacct_line("2", "k", "FAILED", "1:0")
        + sacct_line("3", "k", "PENDING"),
    )
    assert verdicts(vp.preflight(ctx(tmp_path)))["audit.count"] == vm.FAIL


def mde(metric_n: int = 3) -> dict:
    rows = [
        {
            "n1": a,
            "n2": b,
            "mde_sigma_normal": 2.0,
            "mde_sigma_t": 2.4,
            "mde_normal": 0.4,
            "mde_t": 0.48,
        }
        for a, b in ((3, 3), (3, 5), (5, 5))
    ]
    return {"n": metric_n, "mean": 30.0, "std": 0.2, "sigma_ci95": [0.1, 1.2], "mde": rows}


def seed_file(tmp_path: Path, metrics: dict) -> None:
    write_json(tmp_path / "out" / "phase0" / "seed_spread.json", {"metrics": metrics})


def phase0_args(**kw) -> argparse.Namespace:
    return argparse.Namespace(**{"expected_effect": [], "mde_metric": None, **kw})


def test_phase0_prints_sigma_and_the_three_mde_pairs_and_asks_to_decide_when_no_effect_is_declared(
    tmp_path: Path, monkeypatch
) -> None:
    install_stubs(tmp_path, monkeypatch)
    seed_file(tmp_path, {"psnr_8x": mde()})
    v = ctx(tmp_path)
    v.repo = str(tmp_path)  # a repo with no campaign: no declared effects
    items = vp.phase0(v, phase0_args())
    metric = items[0]
    assert metric.verdict == vm.PASS and "sigma_s=0.2" in metric.detail
    for pair in ("3x3", "3x5", "5x5"):
        assert pair in metric.detail
    assert items[-1].verdict == vm.PENDING and "decide which families to drop" in items[-1].detail


def test_phase0_flags_the_families_whose_effect_is_below_the_mde(
    tmp_path: Path, monkeypatch
) -> None:
    install_stubs(tmp_path, monkeypatch)
    seed_file(tmp_path, {"psnr_8x": mde()})
    v = ctx(tmp_path)
    v.repo = str(tmp_path)
    items = vp.phase0(v, phase0_args(expected_effect=["optimiser=0.1", "arch=0.9"]))
    last = items[-1]
    assert (
        last.verdict == vm.FAIL
        and "families below it: optimiser" in last.detail
        and "arch" not in last.detail.split("below it:")[1]
    )
    ok = vp.phase0(v, phase0_args(expected_effect=["arch=0.9"]))[-1]
    assert ok.verdict == vm.PASS


def test_phase0_fails_on_too_few_seeds_or_an_error_row_and_is_missing_without_the_file(
    tmp_path: Path, monkeypatch
) -> None:
    install_stubs(tmp_path, monkeypatch)
    v = ctx(tmp_path)
    v.repo = str(tmp_path)
    assert vp.phase0(v, phase0_args())[0].verdict == vm.MISSING
    seed_file(tmp_path, {"a": mde(2), "b": {"n": 1, "error": "fewer than 2 finite runs"}})
    got = {i.name: i for i in vp.phase0(v, phase0_args())}
    assert got["a"].verdict == vm.FAIL and "only 2 seed(s)" in got["a"].detail
    assert got["b"].verdict == vm.FAIL and "fewer than 2" in got["b"].detail
    (tmp_path / "out" / "phase0" / "seed_spread.json").write_text("{not json")
    assert vp.phase0(v, phase0_args())[0].verdict == vm.FAIL


def test_phase0_compares_effects_on_the_screen_selector_by_default(
    tmp_path: Path, monkeypatch
) -> None:
    install_stubs(tmp_path, monkeypatch)
    v = ctx(tmp_path)  # the real repo: the selector comes from the screen campaign's arms
    seed_file(tmp_path, {"psnr_8x": mde()})
    last = vp.phase0(v, phase0_args(expected_effect=["arch=0.9"]))[-1]
    assert (
        last.verdict == vm.FAIL
        and "val_heldout_slope_dev_unmeasured_mean is not in the file" in last.detail
    )
    seed_file(tmp_path, {"psnr_8x": mde(), "heldout_slope_dev_unmeasured_mean": mde()})
    last = vp.phase0(v, phase0_args(expected_effect=["arch=0.9"]))[-1]
    assert last.verdict == vm.PASS and "on heldout_slope_dev_unmeasured_mean" in last.detail
