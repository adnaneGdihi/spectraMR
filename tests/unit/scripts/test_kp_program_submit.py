"""``kspace_program.py submit``: the result campaigns behind the preflight commit, the selector MDE,
the design gate and the resolved-arm gate, each exercised on the shell it prints or the script it runs."""

from __future__ import annotations

import copy
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from kp_stub_harness import REPO, kp

sys.path.insert(0, str(REPO / "scripts" / "kspace_filling"))
import campaign_gate
import program_submit as psub
from program_lint import lint_script

C0 = REPO / "experiments/inprogress/kspace_filling/relaunch_c0/experiment_11_c0.yaml"
CORE = {
    "physics.coil_processing.estimation.calibration_region": "guaranteed_core",
    "physics.coil_processing.estimation.acs_size": 5,
    "physics.coil_processing.estimation.kernel_size": 5,
}


def render(out: Path, *step: str) -> list[str]:
    _, lines = kp.build_script(
        ["--out", str(out), "--repo", str(REPO), "--results-root", "res", "--dry-run", *step]
    )
    return lines


@pytest.mark.parametrize("name", sorted(psub.RESULT_CAMPAIGNS))
def test_submit_runs_every_gate_before_the_dry_run_and_never_pulls(
    tmp_path: Path, name: str
) -> None:
    lines = render(tmp_path, "submit", name)
    campaign = psub.RESULT_CAMPAIGNS[name]
    text = "\n".join(lines)
    assert lint_script(text) == []
    assert "git pull" not in text and 'test "$(git rev-parse HEAD)" = "$KP_AT"' in text

    def at(fragment: str) -> int:
        return next(i for i, line in enumerate(lines) if fragment in line)

    order = [
        at("KP_AT=$(cat "),
        at("val_heldout_slope_dev_unmeasured_mean || {"),
        at('test "$n_dev" = '),
        at('git diff --quiet "$KP_AT" origin/dev'),
        at("campaign_gate.py --campaign " + campaign + " --region guaranteed_core"),
        at(f"spectramr campaign submit {campaign} --dry-run"),
    ]
    assert order == sorted(order)
    assert lines[-1] == f"spectramr campaign submit {campaign}"
    runs = len(yaml.safe_load((REPO / campaign).read_text())["experiments"])
    assert f'test "$n_dev" = {runs} ' in text


def test_submit_forwards_only_and_tool_flags_to_campaign_submit(tmp_path: Path) -> None:
    lines = render(
        tmp_path,
        "submit",
        "coil_agnostic",
        "--only",
        "experiment_11_c0_coil_agnostic",
        "--",
        "--fresh",
    )
    assert lines[-1].endswith("--only experiment_11_c0_coil_agnostic --fresh")
    assert not any("kp_slurm sbatch" in line for line in lines)


def test_submit_refuses_an_unknown_run_name_and_an_unknown_campaign(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="--only names no run"):
        render(tmp_path, "submit", "relaunch", "--only", "experiment_11_c0,nope")
    with pytest.raises(SystemExit):
        render(tmp_path, "submit", "relaunch_screen")


def test_an_arm_outside_the_preflight_directories_is_refused(tmp_path: Path) -> None:
    doc = {
        "experiments": [
            {"name": "a", "config": "experiments/inprogress/kspace_filling/other/a.yaml"}
        ]
    }
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(doc))
    with pytest.raises(SystemExit, match="never probed"):
        psub._static_checks(str(tmp_path), "c.yaml", None)


def _design(tmp_path: Path, diff_rc: int, dev_runs: int) -> subprocess.CompletedProcess:
    """Run the design gate of a 2-run campaign against a stub git."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    dev = yaml.safe_dump({"experiments": [{"name": str(i)} for i in range(dev_runs)]})
    (bin_dir / "git").write_text(
        f"#!/bin/bash\ncase \"$1\" in diff) exit {diff_rc} ;; show) cat <<'Y'\n{dev}Y\n;; esac\n"
    )
    (bin_dir / "git").chmod(0o755)
    body = "\n".join(
        ["set -euo pipefail", "KP_AT=aaa", *psub.design_gate("c.yaml", ["a.yaml", "b.yaml"])]
    )
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    return subprocess.run(
        ["bash", "-c", body], env=env, capture_output=True, text=True, check=False
    )


def test_the_design_gate_passes_an_unchanged_campaign(tmp_path: Path) -> None:
    r = _design(tmp_path, 0, 2)
    assert r.returncode == 0 and "2 runs, as on origin/dev" in r.stdout


def test_the_design_gate_refuses_a_campaign_dev_changed_after_the_gate(tmp_path: Path) -> None:
    r = _design(tmp_path, 1, 2)
    assert r.returncode == 1 and "origin/dev changed c.yaml" in r.stderr


def test_the_design_gate_refuses_a_clone_on_another_design(tmp_path: Path) -> None:
    """The B4 trap: 23 runs on an un-pulled clone against 35 on dev, here 2 against 3."""
    r = _design(tmp_path, 1, 3)  # a stale clone also differs file by file; the count names it
    assert r.returncode == 1 and "has 2 runs here and 3 on origin/dev" in r.stderr
    assert "origin/dev changed" not in r.stderr


def _arm(tmp_path: Path, name: str = "arm", **estimation: object) -> Path:
    doc = yaml.safe_load(C0.read_text())
    planted = copy.deepcopy(doc)
    planted["physics"]["coil_processing"]["estimation"].update(estimation)
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(planted))
    return path


def _old_arm(tmp_path: Path) -> Path:
    """C0 at the calibration the screen keeps (C0 itself now declares the core)."""
    return _arm(tmp_path, "old", calibration_region="full_input_acs", acs_size=24, kernel_size=12)


def test_campaign_overrides_that_change_the_arm_are_refused(tmp_path: Path) -> None:
    problems = campaign_gate.arm_problems(_old_arm(tmp_path), CORE, "guaranteed_core")
    assert len(problems) == 1 and "preflight probed the arm file without them" in problems[0]
    assert "estimation.acs_size" in problems[0] and "estimation.kernel_size" in problems[0]


def test_an_arm_on_the_old_region_is_refused(tmp_path: Path) -> None:
    problems = campaign_gate.arm_problems(_old_arm(tmp_path), {}, "guaranteed_core")
    assert problems == ["calibration_region resolves to 'full_input_acs', want 'guaranteed_core'"]


def test_an_arm_that_carries_the_core_itself_passes(tmp_path: Path) -> None:
    arm = _arm(tmp_path, calibration_region="guaranteed_core", acs_size=5, kernel_size=5)
    assert campaign_gate.arm_problems(arm, {}, "guaranteed_core") == []
    assert campaign_gate.arm_problems(arm, CORE, "guaranteed_core") == []  # a no-op override


def test_an_arm_that_does_not_resolve_is_refused_not_passed(tmp_path: Path) -> None:
    arm = _arm(tmp_path, calibration_region="core")
    (problem,) = campaign_gate.arm_problems(arm, {}, "guaranteed_core")
    assert problem.startswith("does not resolve")


def test_the_gate_script_exits_1_naming_each_refused_run(tmp_path: Path, capsys) -> None:
    arm = _arm(tmp_path, calibration_region="guaranteed_core", acs_size=5, kernel_size=5)
    doc = {
        "experiments": [
            {"name": "ok", "config": str(arm)},
            {"name": "old", "config": str(_old_arm(tmp_path))},
        ]
    }
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(doc))
    rc = campaign_gate.main(["--campaign", str(tmp_path / "c.yaml"), "--region", "guaranteed_core"])
    out = capsys.readouterr().out
    assert rc == 1 and "ok   ok: guaranteed_core" in out and "FAIL old:" in out
    assert "2 runs, 1 refused" in out
