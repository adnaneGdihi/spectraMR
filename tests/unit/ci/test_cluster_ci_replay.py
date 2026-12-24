"""``ci_pr.sh`` end to end on a planted repository, with ``sbatch`` running each lane in place.

Two rules: a base replay runs over the PR's paths only (#5186 audited the whole corpus and hit
its time limit), and every lane finds Bend 2 before the cargo ``bend-lang`` on ``PATH``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / "scripts" / "ci" / "cluster_ci"
# Like the golden-drift gate: a whole-tree check that is red on every tree, run when the diff
# holds a path under experiments/, whatever the change to it.
DRIFT = {
    "name": "drift",
    "env": {"BASE": "${{ x }}", "HEAD": "${{ x }}"},
    "run": '[ -z "$(git diff --name-only --no-renames "${BASE}...${HEAD}" -- experiments)" ]'
    " || { echo DRIFT; exit 1; }",
}
STEPS = ("Collect changed experiment YAMLs", "Audit each changed YAML")

# The last argument is lane.sh; ${DROP} names a tree whose jobs die without a record.
SBATCH = """#!/bin/bash
for a in "$@"; do [[ "$a" == *LANE_ENV=* ]] && export LANE_ENV="${a##*LANE_ENV=}"; done
echo 1
[[ -n "${DROP:-}" && "${LANE_ENV}" == *"${DROP}"* ]] || bash "${@: -1}" < /dev/null > /dev/null 2>&1
"""
# Prints the file as the audit's report; a file holding a cross mark fails. An exported function,
# because the lane puts the interpreter's own directory, and so a real spectramr, first on PATH.
SPECTRAMR = """() {
echo "${PWD} $2" >> "${AUDITED}"
bend version >> "${AUDITED}.bend"
cat "$2"
! grep -q '\u274c' "$2"
}"""
RED = "\u274c [inherited] the base fails this too\n"
NEW = "\u274c [added] the PR breaks this\n"


def _git(repo: Path, *args: str) -> str:
    cmd = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    cmd += ["-c", "core.hooksPath=/dev/null", *args]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()


def _write(path: Path, text: str, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(mode)


def _commit(repo: Path, files: dict[str, str]) -> str:
    for name, text in files.items():
        _write(repo / "experiments/active" / f"{name}.yaml", text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "c")
    return _git(repo, "rev-parse", "HEAD")


def _judge(tmp_path: Path, base: dict[str, str], pr: dict[str, str], drop: str = ""):
    """The verdict text, and the ``(tree, file)`` pairs audited, for a PR changing ``pr``."""
    repo, venv, bins = tmp_path / "repo", tmp_path / "venv", tmp_path / "bin"
    job = yaml.safe_load((ROOT / ".github/workflows/pr-required.yml").read_text())
    steps = [s for s in job["jobs"]["yaml-audit"]["steps"] if s.get("name") in STEPS]
    assert [s["name"] for s in steps] == list(STEPS)
    workflow = {"on": {"pull_request": None}, "jobs": {"yaml-audit": {"steps": [*steps, DRIFT]}}}
    _write(repo / ".github/workflows/pr-required.yml", yaml.safe_dump(workflow))
    _write(repo / "src/spectramr/__init__.py", "")
    _write(repo / "pyproject.toml", "")
    _write(repo / "scripts/ci/run_required_locally.py", "")
    shutil.copy(ROOT / "scripts/ci/run_required_locally.py", repo / "scripts/ci/")
    _git(repo.parent, "init", "-q", str(repo))
    _commit(repo, {})  # so the base is not the root commit, whose diff would span the corpus
    base_sha = _commit(repo, base)
    head_sha = _commit(repo, pr)

    _write(venv / "bin/activate", "")
    _write(venv / "bin/python", f'#!/bin/bash\nexec "{sys.executable}" "$@"\n', 0o755)
    _write(bins / "sbatch", SBATCH, 0o755)
    for name in ("squeue", "sleep", "ty"):
        _write(bins / name, "#!/bin/bash\n", 0o755)
    _write(bins / "bend", "#!/bin/bash\necho bend-lang 0.2.38\n", 0o755)
    _write(tmp_path / "bend2/bend", "#!/bin/bash\necho bend 2.0.40\n", 0o755)
    audited = tmp_path / "audited"
    env = {
        **os.environ,
        "PATH": f"{bins}:{os.environ['PATH']}",
        "BASH_FUNC_spectramr%%": SPECTRAMR,
        "AUDITED": str(audited),
        "DROP": drop,
        "BEND_BIN_DIR": str(tmp_path / "bend2"),
        "CLUSTER_CI_SOURCE_GIT": str(repo / ".git"),
        "CLUSTER_CI_ROOT": str(tmp_path / "root"),
        "CLUSTER_CI_VENV": str(venv),
        "CLUSTER_CI_ACCOUNT": "none",
    }
    args = ["--head-repo", str(repo), "--head-ref", head_sha, "--base-ref", base_sha]
    done = subprocess.run(
        ["bash", str(TOOL / "ci_pr.sh"), *args, "--name", "x", "--no-unit", "--wait"],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    verdict = tmp_path / "root/verdict/x.txt"
    assert verdict.is_file(), done.stdout + done.stderr
    pairs = [line.split() for line in audited.read_text().splitlines()]
    return verdict.read_text(), sorted((Path(tree).name, f) for tree, f in pairs)


def _lane(text: str) -> str:
    [row] = [r for r in text.splitlines() if r.startswith("lane yaml-audit ")]
    return row


BASE = {"exp_1": RED, "exp_2": RED, "exp_3": "clean\n"}


def test_the_replay_audits_the_prs_files_on_the_base_and_nothing_else(tmp_path: Path) -> None:
    pr = {"exp_1": RED + NEW, "exp_9": "clean\n"}  # exp_2 and exp_3 untouched, exp_9 added
    text, audited = _judge(tmp_path, BASE, pr)
    assert audited == [
        ("prx", "experiments/active/exp_1.yaml"),
        ("prx", "experiments/active/exp_9.yaml"),
        ("replay_x", "experiments/active/exp_1.yaml"),
    ]
    row = _lane(text)
    assert ": FAIL " in row and "new=1 " in row and "[added] the PR breaks this" in row


def test_an_edit_to_an_arm_the_base_already_fails_is_pre_existing(tmp_path: Path) -> None:
    text, _ = _judge(tmp_path, BASE, {"exp_1": "note\n" + RED})
    assert ": PASS " in _lane(text) and "new=0 " in _lane(text)


def test_a_pr_that_only_adds_a_file_still_puts_the_base_in_scope(tmp_path: Path) -> None:
    """The added path does not exist on the base, yet the base's drift must be seen there."""
    text, audited = _judge(tmp_path, BASE, {"exp_9": "clean\n"})
    assert ": PASS " in _lane(text) and "pre-existing=2" in _lane(text)
    assert [tree for tree, _ in audited] == ["prx"]


def test_a_red_arm_the_pr_adds_is_new_although_the_base_is_red_elsewhere(tmp_path: Path) -> None:
    text, _ = _judge(tmp_path, BASE, {"exp_1": "note\n" + RED, "exp_9": RED})
    assert ": FAIL " in _lane(text) and "exp_9.yaml: \u274c [inherited]" in _lane(text)
    assert "exp_1.yaml: \u274c" not in _lane(text)


def test_a_replay_job_that_dies_is_incomplete(tmp_path: Path) -> None:
    text, _ = _judge(tmp_path, BASE, {"exp_1": "note\n" + RED}, drop="/replay/")
    assert ": INCOMPLETE " in _lane(text) and "new=0 " in _lane(text)
    assert text.startswith("required: FAILURE\n") and "undecided: yaml-audit/" in text


def test_job_and_replay_lanes_run_bend_2_not_the_cargo_bend(tmp_path: Path) -> None:
    _judge(tmp_path, BASE, {"exp_1": "note\n" + RED})
    seen = (tmp_path / "audited.bend").read_text().splitlines()
    assert seen == ["bend 2.0.40"] * 2  # the PR's job lane and the base replay
