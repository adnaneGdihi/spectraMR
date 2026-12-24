"""Tests for ``verify_phase2.py`` and ``verify_judge.py``: P2.1 to P2.5 from the files the check scripts and passes wrote."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pytest

from tests.unit.scripts.kp_verify_helpers import (
    install_stubs,
    load,
    sacct_line,
    write_jobs,
    write_json,
)

vm, v2, vj, vst = (
    load("verify_model"),
    load("verify_phase2"),
    load("verify_judge"),
    load("verify_status"),
)
ARM = "arm_a"


@pytest.fixture(autouse=True)
def _stubs(tmp_path: Path, monkeypatch) -> None:
    install_stubs(tmp_path, monkeypatch)


def ctx(tmp_path: Path) -> object:
    return vm.VCtx(out=str(tmp_path / "out"), results_root=str(tmp_path / "res"), uid=1000)


def args(**kw) -> argparse.Namespace:
    return argparse.Namespace(
        **{
            "arm": ARM,
            "k": None,
            "p25_metric": "psnr",
            "p25_reference": None,
            "lower_is_better": False,
            **kw,
        }
    )


def p21_doc(ident=0.1, other=0.4, ok=True) -> dict:
    run = {
        "outer_frac": 0.6,
        "rel_error_identity_perm": ident,
        "rel_error_best_other_perm": other,
        "best_perm": "(0, 1, 2, 3)",
        "rho_0_3_abs_phase_deg": [0.25, 55.0],
    }
    return {"pass": ok, "runs": [run]}


def test_p21_passes_on_the_scripts_own_verdict_and_shows_the_margin(tmp_path: Path) -> None:
    write_json(tmp_path / "out/p2/p21_T1.json", p21_doc())
    write_json(tmp_path / "out/p2/p21_T2.json", p21_doc(ok=False, ident=0.5, other=0.2))
    t1, t2 = v2.p21(ctx(tmp_path))
    assert t1.verdict == vm.PASS and "identity 0.1 vs best other 0.4" in t1.detail
    assert t2.verdict == vm.FAIL and "identity order not confirmed" in t2.detail


def test_p21_without_files_is_missing(tmp_path: Path) -> None:
    assert [i.verdict for i in v2.p21(ctx(tmp_path))] == [vm.MISSING, vm.MISSING]


def p22_doc(falsified, added=0.004) -> dict:
    return {
        "stored_espirit_acs24": {"added_over_floor": 0.005},
        "power_iter_lines24": {"added_over_floor": 0.003},
        "power_iter_lines10": {"added_over_floor": 0.08},
        "power_iter_lines5": {"added_over_floor": 0.4},
        "verdict": {"acs": 5, "added_over_floor": added, "FALSIFIED": falsified},
    }


def test_p22_passes_only_on_an_explicit_false(tmp_path: Path) -> None:
    write_json(tmp_path / "out/p2/p22/p22_summary.json", p22_doc(False))
    assert v2.p22(ctx(tmp_path))[0].verdict == vm.PASS


def test_p22_falsified_prints_the_line_count_recommendation_and_the_c0_variant_requirement(
    tmp_path: Path,
) -> None:
    write_json(tmp_path / "out/p2/p22/p22_summary.json", p22_doc(True, 0.4))
    (item,) = v2.p22(ctx(tmp_path))
    assert (
        item.verdict == vm.FAIL and "smallest tested line count that passes: 5" not in item.detail
    )
    assert "passes: 10" in item.detail and "min_center_fraction >= 10 /" in item.detail
    assert "C0-variant" in item.next and "do not edit C0 in place" in item.next


def test_p22_error_verdict_is_not_a_pass(tmp_path: Path) -> None:
    doc = p22_doc("ERROR")
    doc["power_iter_lines5"] = {"error": "RuntimeError: rank-deficient"}
    write_json(tmp_path / "out/p2/p22/p22_summary.json", doc)
    (item,) = v2.p22(ctx(tmp_path))
    assert item.verdict == vm.FAIL and "'ERROR'" in item.detail and "rank-deficient" in item.detail


@pytest.mark.parametrize(
    ("state", "want"),
    [("TIMEOUT", vm.FAIL), ("CANCELLED by 1000", vm.FAIL), ("PENDING", vm.PENDING)],
)
def test_p21_a_passing_file_from_an_older_job_does_not_pass_while_the_newest_job_is_not_completed(
    tmp_path: Path, monkeypatch, state: str, want: str
) -> None:
    write_json(tmp_path / "out/p2/p21_T1.json", p21_doc())
    write_json(tmp_path / "out/p2/p21_T2.json", p21_doc())
    write_jobs(tmp_path / "out", [("p21", "100"), ("p21", "200")])
    install_stubs(
        tmp_path,
        monkeypatch,
        sacct_line("100", "kp_p21", "COMPLETED") + sacct_line("200", "kp_p21", state, "1:0"),
    )
    (job,) = vst.status(ctx(tmp_path))
    assert job.verdict == want
    items = v2.p21(ctx(tmp_path))
    assert [i.verdict for i in items] == [want, want] and all("p21#200" in i.detail for i in items)


def test_p21_passes_when_the_newest_job_completed(tmp_path: Path, monkeypatch) -> None:
    write_json(tmp_path / "out/p2/p21_T1.json", p21_doc())
    write_json(tmp_path / "out/p2/p21_T2.json", p21_doc())
    write_jobs(tmp_path / "out", [("p21", "100"), ("p21", "200")])
    install_stubs(
        tmp_path,
        monkeypatch,
        sacct_line("100", "kp_p21", "FAILED", "1:0") + sacct_line("200", "kp_p21", "COMPLETED"),
    )
    assert [i.verdict for i in v2.p21(ctx(tmp_path))] == [vm.PASS, vm.PASS]


def test_p21_a_newest_job_slurm_no_longer_knows_is_missing_not_a_pass(
    tmp_path: Path, monkeypatch
) -> None:
    write_json(tmp_path / "out/p2/p21_T1.json", p21_doc())
    write_json(tmp_path / "out/p2/p21_T2.json", p21_doc())
    write_jobs(tmp_path / "out", [("p21", "200")])
    item = v2.p21(ctx(tmp_path))[0]
    assert item.verdict == vm.MISSING and "--since" in item.next


@pytest.mark.parametrize("failed", ["p22", "p22_axis"])
def test_p22_a_stale_pass_is_failed_by_either_newest_job_of_the_step(
    tmp_path: Path, monkeypatch, failed: str
) -> None:
    write_json(tmp_path / "out/p2/p22/p22_summary.json", p22_doc(False))
    ids = {"p22_axis": "301", "p22": "302"}
    write_jobs(tmp_path / "out", [("p21", "300"), *ids.items()])
    install_stubs(
        tmp_path,
        monkeypatch,
        sacct_line("300", "kp_p21", "FAILED", "1:0")
        + "".join(
            sacct_line(i, f"kp_{n}", *(("TIMEOUT", "0:0") if n == failed else ("COMPLETED",)))
            for n, i in ids.items()
        ),
    )
    (item,) = v2.p22(ctx(tmp_path))
    assert item.verdict == vm.FAIL and f"{failed}#{ids[failed]}" in item.detail


def test_p21_a_measured_negative_keeps_each_contrasts_own_verdict(
    tmp_path: Path, monkeypatch
) -> None:
    # The job exits 1 when either contrast fails its check: sacct says FAILED, the files decide.
    write_json(tmp_path / "out/p2/p21_T1.json", p21_doc())
    write_json(tmp_path / "out/p2/p21_T2.json", p21_doc(ok=False, ident=0.5, other=0.2))
    write_jobs(tmp_path / "out", [("p21", "200")])
    install_stubs(tmp_path, monkeypatch, sacct_line("200", "kp_p21", "FAILED", "1:0"))
    t1, t2 = v2.p21(ctx(tmp_path))
    assert t1.verdict == vm.PASS
    assert t2.verdict == vm.FAIL and "identity order not confirmed" in t2.detail


def test_p22_falsified_by_a_job_that_exits_1_keeps_the_recommendation(
    tmp_path: Path, monkeypatch
) -> None:
    write_json(tmp_path / "out/p2/p22/p22_summary.json", p22_doc(True, 0.4))
    write_jobs(tmp_path / "out", [("p22_axis", "301"), ("p22", "302")])
    install_stubs(
        tmp_path,
        monkeypatch,
        sacct_line("301", "kp", "COMPLETED") + sacct_line("302", "kp", "FAILED", "1:0"),
    )
    (item,) = v2.p22(ctx(tmp_path))
    assert item.verdict == vm.FAIL and "min_center_fraction >= 10 /" in item.detail
    assert "C0-variant" in item.next


def test_p22_a_failed_sibling_step_does_not_fail_p22(tmp_path: Path, monkeypatch) -> None:
    write_json(tmp_path / "out/p2/p22/p22_summary.json", p22_doc(False))
    write_jobs(tmp_path / "out", [("p21", "300"), ("p22_axis", "301"), ("p22", "302")])
    install_stubs(
        tmp_path,
        monkeypatch,
        sacct_line("300", "kp_p21", "FAILED", "1:0")
        + sacct_line("301", "kp", "COMPLETED")
        + sacct_line("302", "kp", "COMPLETED"),
    )
    assert v2.p22(ctx(tmp_path))[0].verdict == vm.PASS


def judge_eval(tmp_path: Path, name="override_aa", **over) -> Path:
    doc = {}
    for r in ("mid1", "mid2"):
        doc[f"ring_heldout_slope_{r}_unmeasured_1x"] = {"c1": 1.02, "c2": 1.04}
        doc[f"ring_unsupported_power_{r}_unmeasured_1x"] = 0.05
    doc.update(over)
    return write_json(tmp_path / "res" / ARM / "inference" / name / "final_eval.json", doc)


def test_p23_passes_inside_the_runbook_thresholds(tmp_path: Path) -> None:
    judge_eval(tmp_path)
    items = vj.p23(ctx(tmp_path), args())
    assert [i.name for i in items] == ["p23/mid1", "p23/mid2"] and all(
        i.verdict == vm.PASS for i in items
    )


@pytest.mark.parametrize(
    "over",
    [
        {"ring_heldout_slope_mid1_unmeasured_1x": 1.2},
        {"ring_unsupported_power_mid1_unmeasured_1x": 0.2},
    ],
)
def test_p23_fails_on_a_slope_or_unsupported_power_outside_the_band(tmp_path: Path, over) -> None:
    judge_eval(tmp_path, **over)
    mid1, mid2 = vj.p23(ctx(tmp_path), args())
    assert mid1.verdict == vm.FAIL and mid2.verdict == vm.PASS


def test_p23_picks_the_directory_by_its_columns_not_by_its_age(tmp_path: Path) -> None:
    old = judge_eval(tmp_path, name="override_old")
    newer = write_json(
        tmp_path / "res" / ARM / "inference" / "override_new" / "final_eval.json", {"psnr": 30.0}
    )
    os.utime(old, (1, 1))
    assert newer.stat().st_mtime > old.stat().st_mtime
    assert all(i.verdict == vm.PASS for i in vj.p23(ctx(tmp_path), args()))


def test_p23_without_the_1x_columns_is_missing_and_names_the_yaml_fallback(tmp_path: Path) -> None:
    write_json(
        tmp_path / "res" / ARM / "inference" / "override_x" / "final_eval.json", {"psnr": 30.0}
    )
    (item,) = vj.p23(ctx(tmp_path), args())
    assert item.verdict == vm.MISSING and "p2_inspect.py yaml" in item.next
    assert vj.p23(ctx(tmp_path), args(arm="nope"))[0].verdict == vm.MISSING


def test_p24_reports_each_ring_against_the_reference_lines(tmp_path: Path) -> None:
    gains = {"mid1": 0.98, "mid2": 0.5, "high": 0.02, "outer": float("nan")}
    write_json(
        tmp_path / "res" / ARM / "inference" / "override_g" / "final_eval.json",
        {f"ring_input_noise_gain_{r}_measured_1x": g for r, g in gains.items()},
    )
    items = {i.name: i for i in vj.p24(ctx(tmp_path), args())}
    assert (
        items["p24/mid1"].verdict == vm.PASS
        and "~1: passes the input noise through" in items["p24/mid1"].detail
    )
    assert (
        "between the references" in items["p24/mid2"].detail
        and "pass --k K" in items["p24/mid2"].detail
    )
    assert "~0: ignores it" in items["p24/high"].detail
    assert items["p24/outer"].verdict == vm.FAIL
    with_k = {i.name: i for i in vj.p24(ctx(tmp_path), args(k=2.0))}
    assert "1/K (K=2)" in with_k["p24/mid2"].detail


def test_p24_without_gain_columns_is_missing(tmp_path: Path) -> None:
    judge_eval(tmp_path)
    assert vj.p24(ctx(tmp_path), args())[0].verdict == vm.MISSING


def p25_setup(tmp_path: Path, deltas: dict[str, float], noise: float = 0.5) -> None:
    write_json(
        tmp_path / "res" / ARM / "resolved_config.json",
        {"_declared": {"model": {"model_kwargs": {"reverse_sampling_mode": "single_call_dc"}}}},
    )
    cases = [f"c{i}" for i in range(8)]
    wiggle = [(-1) ** i * noise for i in range(8)]
    for mode, delta in {"single_call_dc": 0.0, **deltas}.items():
        vals = {
            c: 30.0 + delta + w * (0 if mode == "single_call_dc" else 1)
            for c, w in zip(cases, wiggle, strict=True)
        }
        write_json(
            tmp_path / "res" / ARM / "inference" / f"reverse_{mode}" / "final_eval.json",
            {"psnr": vals},
        )


def test_p25_passes_when_no_mode_separates_from_the_arms_own(tmp_path: Path) -> None:
    p25_setup(tmp_path, {"additive": 0.0})
    items = {i.name: i for i in vj.p25(ctx(tmp_path), args())}
    assert items["p25/additive"].verdict == vm.PASS and "paired SE" in items["p25/additive"].detail
    assert items["p25/regret"].verdict == vm.PASS


def test_p25_fails_on_a_mode_that_separates_and_names_the_regret(tmp_path: Path) -> None:
    p25_setup(tmp_path, {"additive": 1.0})
    items = {i.name: i for i in vj.p25(ctx(tmp_path), args())}
    assert items["p25/additive"].verdict == vm.FAIL and items["p25/regret"].verdict == vm.FAIL
    assert "improves on single_call_dc by 1" in items["p25/regret"].detail
    worse = {i.name: i for i in vj.p25(ctx(tmp_path), args(lower_is_better=True))}
    assert worse["p25/regret"].verdict == vm.PASS


def test_p25_tells_a_refused_mode_from_one_never_launched(tmp_path: Path) -> None:
    p25_setup(tmp_path, {})
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "p25_plan_additive.txt").write_text("refused\n")
    items = {i.name: i for i in vj.p25(ctx(tmp_path), args())}
    assert items["p25/additive"].verdict == vm.MISSING and "dry-run" in items["p25/additive"].detail
    assert items["p25/support_ordered_dc"].detail == "never launched"
    assert items["p25/support_ordered_dc+measurement"].verdict == vm.MISSING


def test_p25_scalars_have_no_paired_se(tmp_path: Path) -> None:
    p25_setup(tmp_path, {})
    for mode, v in (("single_call_dc", 30.0), ("additive", 30.1)):
        write_json(
            tmp_path / "res" / ARM / "inference" / f"reverse_{mode}" / "final_eval.json",
            {"psnr": v},
        )
    items = {i.name: i for i in vj.p25(ctx(tmp_path), args())}
    assert (
        items["p25/additive"].verdict == vm.MISSING
        and "no paired SE" in items["p25/additive"].detail
    )


def test_the_p22_limit_equals_the_scripts_falsify_threshold() -> None:
    """The script imports torch, so its constant is read from the AST, not by importing it."""
    import ast

    from tests.unit.scripts.kp_verify_helpers import KS

    tree = ast.parse((KS / "p22_acs_map_quality.py").read_text())
    values = [
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(getattr(t, "id", "") == "FALSIFY_ABOVE" for t in n.targets)
    ]
    assert values == [v2.P22_LIMIT]
