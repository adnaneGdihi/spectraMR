"""Planted cases for the golden-drift-carries-fixture gate (non-negotiable 15).

The golden check's verdict is stubbed: a real run costs about a minute and its own
detection is planted elsewhere. What these tests prove is the policy around it -- which
diffs run the check, and how each of its exit codes is read.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tests.utils.repo_scripts import load_script_module

gate = load_script_module("scripts/ci/check_golden_drift_carries_fixture.py", "golden_drift_gate")

CONFIG_CHANGE = ["src/spectramr/config/schemas/training.py"]
FIXTURE = gate.FIXTURE


class Golden:
    """A stub golden check that records whether it was consulted."""

    def __init__(self, rc: int) -> None:
        self.rc, self.calls = rc, 0

    def __call__(self) -> int:
        self.calls += 1
        return self.rc


# --- the five shapes of the rule ---------------------------------------------


def test_a_config_change_with_drift_and_no_fixture_is_red():
    rc, msg = gate.decide(CONFIG_CHANGE, Golden(1))
    assert rc == 1
    assert "--update-baseline" in msg and "separate" in msg and "PR body" in msg
    assert CONFIG_CHANGE[0] in msg


def test_b_the_same_change_with_the_fixture_regenerated_is_green():
    golden = Golden(0)
    assert gate.decide([*CONFIG_CHANGE, FIXTURE], golden)[0] == 0
    assert golden.calls == 1


def test_c_a_change_outside_scope_skips_without_running_the_check():
    golden = Golden(1)
    rc, msg = gate.decide(["docs/index.rst", "tests/unit/losses/test_l1.py"], golden)
    assert (rc, golden.calls) == (0, 0)
    assert "skipped" in msg


def test_d_a_fixture_update_with_no_drift_is_green():
    golden = Golden(0)
    assert gate.decide([FIXTURE], golden)[0] == 0
    assert golden.calls == 1, "a fixture-only PR must still be checked against its tree"


def test_e_a_fixture_that_still_mismatches_is_red_with_its_own_message():
    rc, msg = gate.decide([*CONFIG_CHANGE, FIXTURE], Golden(1))
    assert rc == 1 and "STILL MISMATCHES" in msg


def test_e_a_fixture_only_change_that_mismatches_is_red():
    assert gate.decide([FIXTURE], Golden(1))[0] == 1


# --- the check could not run, which is neither drift nor a pass ---------------


@pytest.mark.parametrize("golden_rc", [2, 3, -11])
def test_a_golden_check_that_could_not_run_exits_two(golden_rc):
    rc, msg = gate.decide(CONFIG_CHANGE, Golden(golden_rc))
    assert rc == 2 and "GOLDEN DRIFT" not in msg


# --- every scope root, and the path shapes that must or must not match --------


@pytest.mark.parametrize(
    "path",
    [
        "src/spectramr/config/schemas/renames.py",
        "src/spectramr/infrastructure/builders/model_builder.py",
        "src/spectramr/models/registry.py",
        "experiments/inprogress/gan/arm.yaml",
        "plugins/spectramr_baselines/src/spectramr_baselines/x.py",
        "scripts/ci/check_config_golden.py",
        "scripts/ci/config_golden_consumers.py",
        "scripts/ci/check_experiment_configs_load.py",
        "scripts/ci/config_load_baseline.txt",
        "scripts/ci/corpus_yaml.py",
        FIXTURE,
    ],
)
def test_every_scope_entry_runs_the_check(path):
    golden = Golden(1)
    assert gate.decide([path], golden)[0] == 1 and golden.calls == 1


@pytest.mark.parametrize(
    "path",
    [
        "src/spectramr/configuration.py",  # a sibling sharing the prefix without the slash
        "src/spectramr/infrastructure/builders_extra.py",
        "docs/experiments/index.rst",  # the name inside another root
        "experiments_archive/arm.yaml",
        "plugins_legacy/x.py",
        "tests/unit/config/test_settings.py",
    ],
)
def test_prefix_lookalikes_do_not_run_the_check(path):
    golden = Golden(1)
    assert gate.decide([path], golden)[0] == 0 and golden.calls == 0


# --- through real git: merge-base scoping and a move out of scope -------------


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _commit(repo: Path, rel: str, text: str, msg: str) -> str:
    (repo / rel).parent.mkdir(parents=True, exist_ok=True)
    (repo / rel).write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", msg)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q", "-b", "dev")
    _commit(tmp_path, "src/spectramr/config/schema.py", "x = 1\n" * 20, "base")
    return tmp_path


def test_scope_is_the_pr_diff_from_the_merge_base_not_the_base_tip(repo):
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-qb", "pr")
    head = _commit(repo, "docs/note.rst", "doc\n", "pr: docs only")
    _git(repo, "checkout", "-q", "dev")
    dev_tip = _commit(repo, "src/spectramr/config/schema.py", "x = 2\n" * 20, "dev moves on")
    assert base != dev_tip
    golden = Golden(1)
    argv = ["--base", dev_tip, "--head", head, "--repo", str(repo)]
    assert gate.main(argv, golden=golden) == 0 and golden.calls == 0


def test_a_file_moved_out_of_scope_still_counts_as_touching_it(repo):
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "mv", "src/spectramr/config/schema.py", "src/spectramr/legacy_schema.py")
    _git(repo, "commit", "-qm", "move out of config/")
    head = _git(repo, "rev-parse", "HEAD")
    golden = Golden(1)
    assert gate.main(["--base", base, "--head", head, "--repo", str(repo)], golden=golden) == 1
    assert golden.calls == 1


def test_the_lane_runs_this_gate_with_the_pr_range():
    """Wired into the blocking lane, or it is advertised and inert (non-negotiable 16)."""
    import yaml

    workflow = yaml.safe_load(Path(gate.REPO_ROOT, ".github/workflows/pr-required.yml").read_text())
    runs = [
        s
        for job in workflow["jobs"].values()
        for s in job.get("steps", [])
        if "check_golden_drift_carries_fixture.py" in s.get("run", "")
    ]
    assert len(runs) == 1
    assert '--base "${BASE}"' in runs[0]["run"] and '--head "${HEAD}"' in runs[0]["run"]
    assert set(runs[0]["env"]) == {"BASE", "HEAD"}
