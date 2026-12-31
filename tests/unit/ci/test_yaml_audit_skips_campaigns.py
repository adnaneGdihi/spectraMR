"""The yaml-audit step leaves campaigns to the corpus gate, which the lane must then run."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
JOBS = yaml.safe_load((ROOT / ".github/workflows/pr-required.yml").read_text())["jobs"]


@pytest.mark.parametrize("arm_passes", [True, False])
def test_the_audit_step_audits_arms_only(tmp_path: Path, arm_passes: bool) -> None:
    [step] = [s for s in JOBS["yaml-audit"]["steps"] if s.get("name") == "Audit each changed YAML"]
    (tmp_path / "yamls.txt").write_text("experiments/campaigns/c.yaml\nexperiments/active/a.yaml\n")
    stub = f'spectramr() {{ echo "ran $*"; {"true" if arm_passes else "false"}; }}\n'
    run = subprocess.run(
        ["bash", "-e", "-c", stub + step["run"]], cwd=tmp_path, capture_output=True, text=True
    )
    assert "ran audit experiments/active/a.yaml" in run.stdout
    assert "campaigns" not in run.stdout
    assert run.returncode == (0 if arm_passes else 1)


def test_the_blocking_lane_runs_the_campaign_gate() -> None:
    commands = [s.get("run", "") for s in JOBS["architecture"]["steps"]]
    gate = "tests/unit/config/schemas/test_campaign_corpus_gate.py"
    assert (ROOT / gate).is_file()
    assert any(c.startswith("pytest ") and gate in c for c in commands)
    assert "architecture" in JOBS["required"]["needs"]
