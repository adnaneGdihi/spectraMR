"""The ``ty`` lane of ``scripts/ci/cluster_ci/lane.sh``: each tree resolves its own modules."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[3] / "scripts" / "ci" / "cluster_ci"
MODULE = "src/spectramr/mod.py"

# Like ty: modules come from PYTHONPATH first, and a shadowed tree yields no real diagnostics.
STUB_TY = """#!/bin/bash
for f in "$@"; do [[ "$f" == *.py ]] || continue
    if [[ "${PYTHONPATH%%:*}" != "${PWD}/src" ]]; then
        echo "$f:1:1: error[import-not-found] shadowed"
    else
        sed -n "s|^# DIAG \\(.*\\)|$f:1:1: error[rule] \\1|p" "$f"
    fi
done
"""


def _git(repo: Path, *args: str) -> str:
    cmd = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    cmd += ["-c", "core.hooksPath=/dev/null", *args]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()


def _exe(path: Path, text: str) -> Path:
    path.write_text(text)
    path.chmod(0o755)
    return path


def _commit(repo: Path, text: str) -> str:
    (repo / MODULE).write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "c")
    return _git(repo, "rev-parse", "HEAD")


def _new_diagnostics(tmp_path: Path, base_text: str, head_text: str) -> list[str]:
    repo, venv, out = tmp_path / "repo", tmp_path / "venv", tmp_path / "out"
    (repo / "src/spectramr").mkdir(parents=True)
    (venv / "bin").mkdir(parents=True)
    (repo / "src/spectramr/__init__.py").write_text("")
    _git(repo, "init", "-q")
    base = _commit(repo, base_text)
    head = _commit(repo, head_text)
    (venv / "bin/activate").write_text("")
    _exe(venv / "bin/python", f'#!/bin/bash\nexec "{sys.executable}" "$@"\n')
    params = {
        "LANE": "ty",
        "KIND": "ty",
        "WT": repo,
        "OUT_DIR": out,
        "TOOL": TOOL,
        "VENV": venv,
        "BASE": base,
        "HEAD": head,
        "MODE": "pr",
        "TY_BIN": _exe(tmp_path / "ty", STUB_TY),
    }
    env_file = tmp_path / "lane.env"
    env_file.write_text("".join(f"{k}='{v}'\n" for k, v in params.items()))
    env = {**os.environ, "LANE_ENV": str(env_file)}
    subprocess.run(["bash", str(TOOL / "lane.sh")], env=env, check=True, timeout=120)
    return json.loads((out / "lanes/ty.json").read_text())["failed"]


@pytest.mark.parametrize(
    ("head_text", "expected"),
    [
        ("# DIAG old\nx = 1\n", []),
        ("# DIAG old\n# DIAG fresh\n", [f"{MODULE}: error[rule] fresh"]),
        ("# DIAG old\n# DIAG old\n", [f"{MODULE}: error[rule] old"]),
    ],
    ids=["pre-existing", "planted-new", "planted-second-copy"],
)
def test_ty_lane_reports_only_what_the_pr_adds(
    tmp_path: Path, head_text: str, expected: list[str]
) -> None:
    assert _new_diagnostics(tmp_path, "# DIAG old\n", head_text) == expected
