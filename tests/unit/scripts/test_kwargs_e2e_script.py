"""e2e.sh checks out origin/dev into its own worktree and starts every job there (dry run, stub sbatch)."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "kwargs_rescope" / "cluster" / "e2e.sh"
GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.com",
}


def _git(cwd: Path, *args: str) -> str:
    env = {**os.environ, **GIT_ENV}
    out = subprocess.run(
        ["git", *args], cwd=cwd, env=env, capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


def test_e2e_dry_run_builds_a_clean_worktree_and_every_job_starts_in_it(tmp_path: Path) -> None:
    origin, clone, bin_dir = tmp_path / "origin.git", tmp_path / "clone", tmp_path / "bin"
    _git(tmp_path, "init", "-q", "--bare", "-b", "dev", str(origin))
    _git(tmp_path, "clone", "-q", str(origin), str(clone))
    (clone / "marker.txt").write_text("dev\n")
    _git(clone, "add", "marker.txt")
    _git(clone, "commit", "-q", "-m", "dev tip")
    _git(clone, "push", "-q", "origin", "HEAD:dev")
    (clone / "untracked_arm.yaml").write_text("polluter: true\n")  # must not reach the worktree

    calls = tmp_path / "sbatch_calls.txt"
    bin_dir.mkdir()
    stub = bin_dir / "sbatch"
    stub.write_text(f'#!/bin/sh\nprintf "%s\\n" "$*" >> {calls}\necho 4242\n')
    stub.chmod(0o755)
    env = {**os.environ, **GIT_ENV, "PATH": f"{bin_dir}:{os.environ['PATH']}", "PY": sys.executable}
    run = subprocess.run(
        ["bash", str(SCRIPT), "t1"], cwd=clone, env=env, capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr

    wt = clone / "experiments" / "results" / "kwargs_e2e" / "t1" / "wt"
    tip = _git(clone, "rev-parse", "origin/dev")
    assert _git(wt, "rev-parse", "HEAD") == tip
    assert not (wt / "untracked_arm.yaml").exists()
    assert _git(wt, "log", "--oneline", "-1") in run.stdout

    jobs = calls.read_text().splitlines()
    assert len(jobs) == 3 + 14
    account = re.search(r'CPU="(--account=\S+)', SCRIPT.read_text()).group(1)
    for job in jobs:
        assert f"cd {wt} && pwd && git log --oneline -1" in job
        assert account in job
        assert "--partition" not in job and "--gres" not in job
    gpu = [j for j in jobs if "--gpus=1" in j]
    assert len(gpu) == 1 + 14
    text = "\n".join(jobs)
    for marker in (
        "GOLDEN_EXIT=",
        "CONFIG_LOAD_EXIT=",
        "CENSUS_EXIT=",
        "PYTEST_EXIT=",
        "BEND_EXIT=",
        "SMOKE_EXIT=",
        "AUDIT_EXIT=",
        "CENSUS_KINDS",
    ):
        assert marker in text
    assert "read back:" in run.stdout
