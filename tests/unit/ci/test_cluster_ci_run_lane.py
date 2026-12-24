"""The guards job reads the base branch and a token from GitHub context; the lane must derive both."""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[3]
_PATH = _ROOT / "scripts" / "ci" / "cluster_ci" / "run_lane.py"
sys.path.insert(0, str(_PATH.parent))
_SPEC = importlib.util.spec_from_file_location("cluster_ci_run_lane", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
run_lane = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(run_lane)

_STEP = {
    "name": "io pin",
    "env": {
        "GITHUB_TOKEN": "${{ github.token }}",
        "BASE_REF": "${{ github.event.pull_request.base.ref }}",
    },
}


def _gh(monkeypatch, returncode: int, stdout: str) -> None:
    done = subprocess.CompletedProcess(["gh"], returncode, stdout=stdout, stderr="no auth")
    monkeypatch.setattr(run_lane.subprocess, "run", lambda *a, **k: done)


def test_derives_base_ref_and_token(monkeypatch):
    _gh(monkeypatch, 0, "tok\n")
    assert run_lane.workflow_context([_STEP], {"BASE_BRANCH": "dev"}) == {
        "BASE_REF": "dev",
        "GITHUB_TOKEN": "tok",
    }


def test_missing_base_branch_raises(monkeypatch):
    _gh(monkeypatch, 0, "tok\n")
    with pytest.raises(SystemExit, match="BASE_BRANCH"):
        run_lane.workflow_context([_STEP], {"BASE_BRANCH": ""})


def test_gh_failure_raises(monkeypatch):
    _gh(monkeypatch, 1, "")
    with pytest.raises(SystemExit, match="gh auth token"):
        run_lane.workflow_context([_STEP], {"BASE_BRANCH": "dev"})


def test_guards_job_of_this_tree_resolves():
    runner = run_lane.load_runner(_ROOT)
    workflow = runner.load_workflow(_ROOT / ".github" / "workflows" / "pr-required.yml")
    [plan] = runner.plan_jobs(workflow, {"guards"})
    env = {"BASE": "a", "HEAD": "b", "BASE_BRANCH": "dev", "GITHUB_TOKEN": "tok"}
    env.update(run_lane.workflow_context(plan.steps, env))
    for step in plan.steps:
        for key, raw in (step.get("env") or {}).items():
            runner._resolve_env(key, str(raw), env)
