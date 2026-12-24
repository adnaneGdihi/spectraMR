"""Planted inputs for the cluster-CI lane parsers and the workflow-job lane runner.

``lane_results.py`` turns raw output into failure ids and ``run_lane.py`` runs one
``pr-required.yml`` job through the tree's own ``run_required_locally.py``. Each parser
shape that could drop a failure is planted: a killed shard, a missing shard, a ty
diagnostic that only moved lines, a duplicated one, and a failing step of a planted
workflow driven end to end through the real runner.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from tests.utils.repo_scripts import require_repo_file


def _load(name: str) -> ModuleType:
    path = require_repo_file(f"scripts/ci/cluster_ci/{name}.py")
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(f"_cluster_ci_{name}", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _events(path: Path, *events: dict) -> Path:
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    return path


def test_failures_and_errors_become_ids_passes_and_skips_do_not(tmp_path: Path) -> None:
    lr = _load("lane_results")
    log = _events(
        tmp_path / "s.jsonl",
        {"kind": "failure", "nodeid": "t.py::a"},
        {"kind": "error", "nodeid": "t.py::b"},
        {"kind": "skipped", "nodeid": "t.py::c"},
        {"kind": "warning", "message": "w"},
        {"kind": "session_end", "exitstatus": 1},
    )
    assert lr.event_ids([log], prefix="u::") == ["u::t.py::a", "u::t.py::b"]


def test_a_killed_shard_is_an_id_not_a_clean_shard(tmp_path: Path) -> None:
    lr = _load("lane_results")
    log = _events(tmp_path / "shard_003.jsonl", {"kind": "skipped", "nodeid": "x"})
    assert lr.event_ids([log]) == ["incomplete:shard_003.jsonl"]


def test_a_missing_shard_log_is_counted(tmp_path: Path) -> None:
    lr = _load("lane_results")
    log = _events(tmp_path / "shard_000.jsonl", {"kind": "session_end"})
    assert lr.event_ids([log], expected=2) == ["incomplete:1 of 2 logs missing"]
    assert lr.event_ids([log], expected=1) == []


def test_confirm_candidates_skip_base_failures_and_dead_shard_marks() -> None:
    lr = _load("lane_results")
    pr = {"failed": ["u::old", "u::new", "u::incomplete:shard_023.jsonl"]}
    assert lr.confirm_candidates(pr, {"failed": ["u::old"]}) == ["u::new"]
    assert lr.confirm_candidates(pr, None) == ["u::new", "u::old"]


@pytest.mark.parametrize(
    "pr_alone, base_alone, expected",
    [
        (["u::a"], [], ["u::a"]),  # fails alone on the PR only: a regression
        ([], [], []),  # passes alone on the PR: neighbour effect or flake
        (["u::a"], ["u::a"], []),  # fails alone on both: the base's debt
        (["u::incomplete:pr.jsonl"], [], ["u::a"]),  # dead PR re-run: confirm, never excuse
        (["u::a"], ["u::a", "u::incomplete:base.jsonl"], ["u::a"]),  # dead base vouches none
    ],
)
def test_confirmed_needs_a_failure_alone_on_the_pr_and_none_on_the_base(
    pr_alone: list[str], base_alone: list[str], expected: list[str]
) -> None:
    assert _load("lane_results").confirmed(["u::a"], pr_alone, base_alone) == expected


def test_confirm_cli_reads_both_event_logs(tmp_path: Path, capsys) -> None:
    lr = _load("lane_results")
    (tmp_path / "c.txt").write_text("unit::t.py::a\nunit::t.py::b\n")
    end = {"kind": "session_end"}
    _events(
        tmp_path / "pr.jsonl",
        {"kind": "failure", "nodeid": "t.py::a"},
        {"kind": "failure", "nodeid": "t.py::b"},
        end,
    )
    _events(tmp_path / "base.jsonl", {"kind": "failure", "nodeid": "t.py::b"}, end)
    lr.main(
        [
            "confirm",
            "--candidates",
            str(tmp_path / "c.txt"),
            "--prefix",
            "unit::",
            "--pr-events",
            str(tmp_path / "pr.jsonl"),
            "--base-events",
            str(tmp_path / "base.jsonl"),
        ]
    )
    assert capsys.readouterr().out.split() == ["unit::t.py::a"]


def test_ty_delta_ignores_moved_lines_and_counts_a_second_copy() -> None:
    lr = _load("lane_results")
    base = "src/a.py:10:5: error[unresolved-reference] Name `x` used when not defined\n"
    moved = base.replace(":10:", ":42:")
    assert lr.ty_delta(moved, base) == []
    assert lr.ty_delta(moved + base, base) == [
        "src/a.py: error[unresolved-reference] Name `x` used when not defined"
    ]
    twice = moved + moved.replace(":42:", ":50:") + moved.replace(":42:", ":60:")
    assert lr.ty_delta(twice, base)[0].endswith("(x2)")


def test_a_record_cannot_claim_ok_over_its_own_failures(tmp_path: Path) -> None:
    lr = _load("lane_results")
    rec = lr.write_record(tmp_path / "l.json", "x", "extra", "ok", ["f"], [])
    assert rec["status"] == "fail"
    with pytest.raises(ValueError):
        lr.write_record(tmp_path / "l.json", "x", "extra", "green", [], [])


def test_output_ids_survive_a_base_that_is_red_for_the_same_reason(tmp_path: Path) -> None:
    """A step red on both trees: counts, timings and checkout paths must not make every line
    new, while a line the PR adds must still be new."""
    rl = _load("run_lane")
    base_tree, pr_tree = tmp_path / "wt" / "base_abc", tmp_path / "wt" / "pr4749"
    base = rl.output_ids("j", "s", f"FAIL 3 entries in {base_tree}/a.py (0.41s)\n", base_tree)
    same = rl.output_ids("j", "s", f"FAIL 4 entries in {pr_tree}/a.py (1.07s)\n", pr_tree)
    added = rl.output_ids(
        "j", "s", f"FAIL 4 entries in {pr_tree}/a.py (1.07s)\nNEW: b.py\n", pr_tree
    )
    assert set(same) - set(base) == set()
    assert set(added) - set(base) == {"j/s: NEW: b.py"}


def _report(arm: str, *checks: str, red: bool = True) -> str:
    """One arm's block, in the shape the yaml-audit step prints it."""
    path = f"experiments/active/{arm}.yaml"
    head = [
        f"::group::audit {path}",
        "15:00:37 [INFO    ] spectramr.core.shape_contracts: contracts are off",
        f"[SPEC] {arm}",
        "  data:",
        "    dataset_type:        nifti_paired",
    ]
    tail = [f"::error file={path}::Tier 0+1 audit failed"] if red else []
    return "\n".join([*head, *checks, *tail, "::endgroup::"]) + "\n"


_RED = "\u274c [undersampling_block_is_applied] nothing applies it"
_GREEN = "\u2705 [held_out_test_declared] role=None\n     detail of a passed check"
_STEP = "yaml-audit/audit"


def _ids(text: str) -> set[str]:
    return set(_load("run_lane").output_ids("yaml-audit", "audit", text, Path("/nowhere/wt")))


def test_a_red_arm_yields_its_failed_checks_not_its_whole_report() -> None:
    """#5186: one red arm became 235 ids, one per line of its report."""
    text = _report("exp_51", _GREEN, _RED + "\n     fix: declare it") + _report(
        "exp_52", _GREEN, red=False
    )
    arm = f"{_STEP}: audit experiments/active/exp_51.yaml"
    assert _ids(text) == {
        f"{arm}: \u274c [undersampling_block_is_applied] nothing applies it",
        f"{arm}: fix: declare it",
        f"{arm}: ::error file=experiments/active/exp_51.yaml::Tier #+# audit failed",
    }


_BASE = _report("exp_51", _GREEN, _RED)


@pytest.mark.parametrize(
    "pr, expected",
    [
        pytest.param(
            _report("exp_51", _GREEN, _RED, "\u274c [other] y"), "\u274c [other] y", id="check"
        ),
        pytest.param(
            _report("exp_51", _GREEN, _RED, "\u26a0 [strict] y"), "\u26a0 [strict] y", id="warning"
        ),
        # The same message in an arm whose name differs only by a digit.
        pytest.param(_BASE + _report("exp_52", _GREEN, _RED), "exp_52.yaml: \u274c", id="arm"),
        pytest.param(
            _report("exp_51", _GREEN, _RED + "\n     - key_b"), ": - key_b", id="continuation"
        ),
        pytest.param(
            _report("exp_51", _RED, _GREEN, "Error: died"), "Error: died", id="after-a-pass"
        ),
        pytest.param(
            _report("exp_51", "Error: no such model"), "Error: no such model", id="no-cross-mark"
        ),
        pytest.param(
            _report("exp_51", "Traceback (most recent call last):", "KeyError: 'k'", _GREEN, _RED),
            "KeyError: 'k'",
            id="traceback-before-the-checks",
        ),
        pytest.param(
            _report("exp_51", "15:00:38 [ERROR   ] x: broken", _GREEN, _RED),
            "x: broken",
            id="error-record-before-the-checks",
        ),
        pytest.param(_BASE + "KeyError: 'stderr'\n", ": KeyError: 'stderr'", id="stderr"),
        # Killed inside a group: no ::error and no ::endgroup:: ever came.
        pytest.param(
            _BASE + "::group::audit experiments/active/exp_53.yaml\nKilled\n",
            "exp_53.yaml: Killed",
            id="killed-in-a-group",
        ),
    ],
)
def test_a_new_failure_beside_an_inherited_one_stays_new(pr: str, expected: str) -> None:
    """The step is red on both trees, so only the line id can show what the PR added."""
    new = _ids(pr) - _ids(_BASE)
    assert any(expected in i for i in new), new


def test_groups_without_an_error_marker_are_kept_whole() -> None:
    assert _ids("::group::a\nplain finding\n::endgroup::\n") == {f"{_STEP}: a: plain finding"}


@pytest.mark.parametrize(
    "base, pr",
    [
        ("exp/f4_ft.yaml", "exp/f5_ft.yaml"),
        ("exp/arm-01.yaml", "exp/arm-02.yaml"),
        ("torch 2.9 CVE-2026-1", "torch 2.9 CVE-2026-2"),
        ("a.py:1:1: F401 x", "a.py:1:1: F841 x"),
        ("x" * 250 + "a", "x" * 250 + "b"),
    ],
)
def test_two_failures_that_differ_only_in_a_name_are_two_ids(base: str, pr: str) -> None:
    assert _ids(pr) - _ids(base)


@pytest.mark.parametrize(
    "base, pr",
    [
        ("a.py:10:5: F401 x", "a.py:42:7: F401 x"),
        ("3/40 failed in 0.41s (12 ms)", "4/41 failed in 1.07s (9 ms)"),
        ("at 2026-12-21T15:00:37 x=0.5", "at 2026-12-22T09:14:01 x=0.25"),
        ("15:00:37 [INFO    ] a", "15:00:38 [INFO    ] b"),
        ("I1221 15:00:35.27 1 torch: a", "I1222 15:00:35.27 2 torch: b"),
    ],
)
def test_counts_line_numbers_times_and_info_records_do_not_make_a_failure_new(
    base: str, pr: str
) -> None:
    assert _ids(pr) - _ids(base) == set()


def test_a_long_failure_list_is_not_cut() -> None:
    assert len(_ids("\n".join(f"exp/a{i}.yaml" for i in range(1000)))) == 1000


def test_scope_gated_whole_tree_steps_are_replayable_added_line_gates_are_not() -> None:
    """The golden-drift shape: on the base its scope is empty, so it passed vacuously while
    dev's own fixture was stale (2412 keys) and the PR was blamed for that drift."""
    rl = _load("run_lane")
    steps = [
        {
            "name": "lint",
            "run": 'python scripts/ci/lint_changed_lines.py --base "${BASE}" --head "${HEAD}"',
        },
        {
            "name": "pairing",
            "run": "python scripts/ci/check_test_paired_with_source.py --base $BASE --head $HEAD",
        },
        {
            "name": "golden",
            "run": 'python scripts/ci/check_golden_drift_carries_fixture.py --base "${BASE}"',
        },
        {"name": "collect", "id": "changed", "run": 'git diff "${BASE}...${HEAD}" > yamls.txt'},
        {"name": "audit", "if": "steps.changed.outputs.any == 'true'", "run": "spectramr audit x"},
        {"name": "tree-wide", "run": "python scripts/ci/check_witness_corpus.py"},
    ]
    assert rl.replayable_steps(steps) == ["golden", "collect", "audit"]
    assert rl.replay_needs(steps) == {"golden": [], "collect": [], "audit": ["collect"]}


@pytest.mark.parametrize(
    "red, needs, expected",
    [
        (["golden"], {"golden": [], "collect": [], "audit": ["collect"]}, ["golden"]),
        (["audit"], {"golden": [], "collect": [], "audit": ["collect"]}, ["collect", "audit"]),
        (["golden"], None, ["golden", "collect", "audit"]),  # older record: every step
    ],
)
def test_a_replay_runs_the_red_steps_and_their_producers_only(
    tmp_path: Path, red: list[str], needs: dict | None, expected: list[str]
) -> None:
    """#4749: replaying the whole job ran the corpus-wide audit past its 1.5 h limit."""
    lr = _load("lane_results")
    for root, failed in (("pr", [f"yaml-audit/{s}" for s in red]), ("base", [])):
        (tmp_path / root).mkdir()
        rec = {
            "mirrors": "pr-required.yml:yaml-audit",
            "failed": failed,
            "replayable": ["golden", "collect", "audit"],
        }
        if needs is not None:
            rec["replay_needs"] = needs
        (tmp_path / root / "yaml-audit.json").write_text(json.dumps(rec))
    assert lr.replay_plan(tmp_path / "pr", tmp_path / "base") == [
        ("yaml-audit", "yaml-audit", expected)
    ]


def test_replay_is_planned_only_for_a_scoped_step_red_on_the_pr_and_green_on_the_base(
    tmp_path: Path,
) -> None:
    lr = _load("lane_results")
    (tmp_path / "pr").mkdir()
    (tmp_path / "base").mkdir()

    def lane(root: str, name: str, failed: list[str]) -> None:
        rec = {"mirrors": f"pr-required.yml:{name}", "failed": failed, "replayable": ["golden"]}
        (tmp_path / root / f"{name}.json").write_text(json.dumps(rec))

    lane("pr", "yaml-audit", ["yaml-audit/golden", "yaml-audit/golden: 2412 key(s) changed"])
    lane("base", "yaml-audit", [])
    lane("pr", "guards", ["guards/golden"])
    lane("base", "guards", ["guards/golden"])  # red on the base too: no replay needed
    lane("pr", "lint-diff", ["lint-diff/ruff"])  # red, but not a replayable step
    lane("base", "lint-diff", [])
    plan = lr.replay_plan(tmp_path / "pr", tmp_path / "base")
    assert plan == [("yaml-audit", "yaml-audit", ["golden"])]


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git for the planted tree")
def test_run_lane_reports_a_failing_step_of_a_planted_workflow(tmp_path: Path) -> None:
    """End to end through the REAL runner: one job, one failing step, one passing step."""
    repo = tmp_path / "tree"
    (repo / "scripts" / "ci").mkdir(parents=True)
    (repo / ".github" / "workflows").mkdir(parents=True)
    shutil.copy(require_repo_file("scripts/ci/run_required_locally.py"), repo / "scripts/ci/")
    workflow = {
        "on": {"pull_request": None},
        "jobs": {
            "guards": {
                "steps": [
                    {
                        "name": "layering",
                        "run": "echo 'NEW violation: src/x.py imports cli'; exit 1",
                    },
                    {"name": "docs", "run": "true"},
                    {"name": "secret scan", "uses": "some-org/scanner@v1"},
                ]
            }
        },
    }
    (repo / ".github/workflows/pr-required.yml").write_text(yaml.safe_dump(workflow))
    out = tmp_path / "guards.json"
    env = {**os.environ, "BASE": "a", "HEAD": "b"}
    tool = require_repo_file("scripts/ci/cluster_ci/run_lane.py")
    subprocess.run(
        [
            sys.executable,
            str(tool),
            "--repo",
            str(repo),
            "--job",
            "guards",
            "--out",
            str(out),
            "--logdir",
            str(tmp_path / "logs"),
        ],
        env=env,
        check=True,
    )
    rec = json.loads(out.read_text())
    assert rec["status"] == "fail" and rec["mirrors"] == "pr-required.yml:guards"
    assert "guards/layering" in rec["failed"]
    assert "guards/layering: NEW violation: src/x.py imports cli" in rec["failed"]
    assert not any(f.startswith("guards/docs") for f in rec["failed"])
    assert rec["unrunnable"] == [
        "guards/secret scan: uses: some-org/scanner has no local equivalent"
    ]
