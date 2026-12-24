"""``kspace_program.py``: the gates between steps, each exercised by running the shell it prints.

The preflight audit loop and the fastMRI exit logic are run under bash with a stub ``spectramr``
or ``python`` on PATH. Each gate has a mutation that must turn its test red: ``exit $fail`` ->
``exit 0`` for the audit, and a dropped commit comparison for ``screen``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "kspace_filling" / "kspace_program.py"
sys.path.insert(0, str(SCRIPT.parent))
SPEC = importlib.util.spec_from_file_location("kspace_program_gates", SCRIPT)
kp = importlib.util.module_from_spec(SPEC)
sys.modules["kspace_program_gates"] = kp
SPEC.loader.exec_module(kp)

import program_core as core  # noqa: E402
import yaml  # noqa: E402
from program_gates import campaign_selector, selector_regex  # noqa: E402
from program_stage_a import missing_preconditions  # noqa: E402
from program_steps import audit_loop, audit_time  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from kp_stub_harness import prepare  # noqa: E402

BASE = ["--repo", str(REPO), "--results-root", "res/cohort", "--dry-run"]


def script(out: Path, *step: str) -> str:
    _, lines = kp.build_script(["--out", str(out), *BASE, *step])
    return "\n".join(lines)


def job_body(text: str, name: str) -> str:
    """The shell of one job, without the ``cd``/venv prefix."""
    call = next(
        shlex.split(m.group(1))
        for line in text.splitlines()
        if (m := re.search(r"\$\(kp_slurm sbatch (.*)\)$", line))
        and f"--job-name=kp_{name} " in line + " "
    )
    wrap = call[call.index("--wrap") + 1]
    return wrap.split("SPECTRAMR_SUPPRESS_CLINICAL_WARNING=1 && ", 1)[1]


def stub(tmp_path: Path, name: str, body: str) -> dict[str, str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    f = bin_dir / name
    f.write_text("#!/bin/bash\n" + body)
    f.chmod(0o755)
    return {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}


ARMS = ["a/ok1.yaml", "a/bad.yaml", "a/ok2.yaml"]


def test_the_audit_loop_fails_the_job_and_names_the_failing_arm(tmp_path: Path) -> None:
    fails, marker = tmp_path / "fails.txt", tmp_path / "count"
    env = stub(tmp_path, "spectramr", '[ "$3" = "a/bad.yaml" ] && exit 2; exit 0\n')
    body = audit_loop(ARMS, str(fails), str(marker))
    r = subprocess.run(["bash", "-c", body], env=env, capture_output=True, text=True, check=False)
    assert r.returncode != 0
    assert fails.read_text().split() == ["a/bad.yaml"]
    assert marker.read_text().strip() == "3"  # it audited every arm, not just up to the failure


def test_the_audit_loop_passes_when_every_arm_does(tmp_path: Path) -> None:
    env = stub(tmp_path, "spectramr", "exit 0\n")
    marker = tmp_path / "count"
    body = audit_loop(ARMS, str(tmp_path / "fails.txt"), str(marker))
    assert subprocess.run(["bash", "-c", body], env=env, check=False).returncode == 0
    assert not (tmp_path / "fails.txt").exists() and marker.read_text().strip() == "3"


def test_mutating_the_exit_makes_the_failing_audit_invisible(tmp_path: Path) -> None:
    """Planted mutation: with ``exit 0`` the failing arm no longer fails the job, so the test above would be red."""
    env = stub(tmp_path, "spectramr", '[ "$3" = "a/bad.yaml" ] && exit 2; exit 0\n')
    body = audit_loop(ARMS, str(tmp_path / "f"), str(tmp_path / "c"))
    assert "exit $fail" in body
    mutated = body.replace("exit $fail", "exit 0")
    assert subprocess.run(["bash", "-c", mutated], env=env, check=False).returncode == 0


def test_the_gate_requires_the_full_count_and_writes_the_commit(tmp_path: Path) -> None:
    text = script(tmp_path / "o", "preflight")
    gate = job_body(text, "preflight_gate")
    out = tmp_path / "o"
    out.mkdir()
    n = len(re.findall(r"\.yaml", job_body(text, "preflight_audit").split("; do")[0]))
    marker = out / "preflight_audit.count"
    env = {**os.environ, "KP_SHA": "abc123"}
    marker.write_text(f"{n - 1}\n")
    assert subprocess.run(["bash", "-c", gate], env=env, check=False).returncode != 0
    assert not (out / "preflight.ok").exists()
    marker.write_text(f"{n}\n")
    assert subprocess.run(["bash", "-c", gate], env=env, check=False).returncode == 0
    assert (out / "preflight.ok").read_text().strip() == "abc123"
    assert "--export=ALL,KP_SHA=$KP_SHA" in text and "KP_SHA=$(git rev-parse HEAD)" in text


def test_the_audit_time_is_stated_from_a_per_arm_estimate() -> None:
    assert (
        audit_time(["x/relaunch_c0/a.yaml"] * 2) == "00:13:00"
    )  # 2 x 45 s x 1.5 = 2.25 min, rounded up to 3, + 10
    assert audit_time(["x/phase5_transformers/a.yaml"] * 2) == "00:15:00"
    assert audit_time(["x/coil_agnostic/a.yaml"] * 2) == "00:13:00"
    assert "assumed 45 s per relaunch or coil-agnostic arm, 90 s per transformer arm" in script(
        Path("/o"), "preflight"
    )


def _screen_checks(tmp_path: Path, *flags: str) -> list[str]:
    return [
        line
        for line in script(tmp_path / "o", "screen", *flags).splitlines()
        if "preflight.ok" in line or "seed_spread" in line
    ]


def _screen(tmp_path: Path, recorded: str | None, *flags: str, **env: str):
    """Run the printed screen under the stubs with ``preflight.ok`` holding ``recorded``."""
    script_path, full, stub_dir, out = prepare(tmp_path, ["screen", *flags], [], **env)
    if recorded is not None:
        (out / "preflight.ok").write_text(recorded + "\n")
    r = subprocess.run(
        ["bash", str(script_path)], env=full, capture_output=True, text=True, check=False
    )
    log = stub_dir / "spectramr.log"
    git = (stub_dir / "git.log").read_text().splitlines()
    return r, git, log.read_text().splitlines() if log.exists() else []


def test_screen_submits_at_the_preflight_commit_after_dev_moved(tmp_path: Path) -> None:
    """preflight passed at aaa (HEAD), dev moved to bbb: the screen submits at aaa and never pulls."""
    r, git, calls = _screen(tmp_path, "aaa", "--skip-mde-check", KP_ORIGIN="bbb")
    assert r.returncode == 0, r.stderr
    assert not any("pull" in g or "merge " in g or "checkout" in g for g in git)
    assert "git merge-base --is-ancestor aaa origin/dev" in git
    assert (
        len(calls) == 2
        and calls[0].endswith("--dry-run")
        and "submitting at the gate commit aaa" in r.stdout
    )


def test_screen_refuses_a_gate_written_at_another_commit(tmp_path: Path) -> None:
    r, git, calls = _screen(tmp_path, "ccc", "--skip-mde-check", KP_ORIGIN="bbb")
    assert r.returncode == 1 and "the gate passed at ccc but HEAD is aaa" in r.stderr
    assert calls == [] and not any("pull" in g for g in git)


def test_screen_refuses_a_gate_commit_that_left_dev(tmp_path: Path) -> None:
    r, _, calls = _screen(tmp_path, "aaa", "--skip-mde-check", KP_ORIGIN="bbb", KP_ANCESTOR="1")
    assert r.returncode == 1 and "not on origin/dev" in r.stderr and calls == []


def test_screen_refuses_without_a_gate_file(tmp_path: Path) -> None:
    r, _, calls = _screen(tmp_path, None, "--skip-mde-check")
    assert r.returncode == 1 and "no gate file" in r.stderr and calls == []


def test_mutated_screen_without_the_commit_comparison_submits_a_stale_gate(tmp_path: Path) -> None:
    def drop(text: str) -> str:
        return (
            "\n".join(line for line in text.splitlines() if "the gate passed at" not in line) + "\n"
        )

    script_path, full, stub_dir, out = prepare(
        tmp_path, ["screen", "--skip-mde-check"], [], mutate=drop, KP_ORIGIN="bbb"
    )
    (out / "preflight.ok").write_text("ccc\n")
    subprocess.run(["bash", str(script_path)], env=full, capture_output=True, check=False)
    # test_screen_refuses_a_gate_written_at_another_commit would be red
    assert (stub_dir / "spectramr.log").exists()


def test_skipping_the_preflight_check_falls_back_to_the_pulling_guard(tmp_path: Path) -> None:
    text = script(tmp_path / "o", "screen", "--skip-preflight-check")
    assert "git pull --ff-only" in text and "preflight.ok" not in text


SELECTOR = "val_heldout_slope_dev_unmeasured_mean"


def _mde_line(tmp_path: Path) -> tuple[str, Path]:
    line = next(
        line for line in script(tmp_path / "o", "screen").splitlines() if "seed_spread.json" in line
    )
    spread = tmp_path / "o" / "phase0" / "seed_spread.json"
    spread.parent.mkdir(parents=True, exist_ok=True)
    return line, spread


def _gate(line: str, spread: Path, metrics: dict | None) -> int:
    spread.write_text("" if metrics is None else json.dumps({"metrics": metrics}))
    return subprocess.run(["bash", "-c", line], capture_output=True, check=False).returncode


ROW = {"std": 1.0, "mde": [{"n1": 3}]}


def test_the_screen_reads_its_selector_from_the_campaign_arms() -> None:
    assert campaign_selector(str(REPO), core.SCREEN_CAMPAIGN) == SELECTOR


def test_screen_needs_an_mde_on_the_selector_not_just_a_file(tmp_path: Path) -> None:
    line, spread = _mde_line(tmp_path)
    assert SELECTOR in line
    assert _gate(line, spread, None) != 0  # what a failed read used to leave behind
    assert _gate(line, spread, {SELECTOR: {"error": "fewer than 2 finite runs"}}) != 0
    assert _gate(line, spread, {SELECTOR: ROW}) == 0
    assert _gate(line, spread, {SELECTOR.removeprefix("val_"): ROW}) == 0
    assert "rm -f" in script(tmp_path / "o", "phase0", "--seed-metrics", "x", "--adam-arm", "a")


@pytest.mark.parametrize("other", ["psnr_8x", "nmse_8x", f"{SELECTOR}_8x", "m"])
def test_an_mde_on_another_metric_does_not_open_the_screen(tmp_path: Path, other: str) -> None:
    line, spread = _mde_line(tmp_path)
    assert _gate(line, spread, {other: ROW, SELECTOR: {"error": "fewer than 2 finite runs"}}) != 0
    assert _gate(line, spread, {other: ROW}) != 0


def test_mutated_gate_that_takes_any_metric_opens_on_psnr(tmp_path: Path) -> None:
    line, spread = _mde_line(tmp_path)
    loose = line.replace(") == s)", ") != s)")
    assert loose != line
    # test_an_mde_on_another_metric_does_not_open_the_screen would be red
    assert _gate(loose, spread, {"psnr_8x": ROW}) == 0


def test_a_campaign_whose_arms_disagree_on_the_selector_is_refused(tmp_path: Path) -> None:
    arms = []
    for i, metric in enumerate((SELECTOR, "val_psnr")):
        arm = tmp_path / f"arm{i}.yaml"
        arm.write_text(yaml.safe_dump({"early_stopping": {"metric": metric}}))
        arms.append({"name": f"a{i}", "config": arm.name})
    (tmp_path / "c.yaml").write_text(yaml.safe_dump({"experiments": arms}))
    with pytest.raises(SystemExit, match=r"one early_stopping\.metric"):
        campaign_selector(str(tmp_path), "c.yaml")


def test_phase0_always_measures_the_selector(tmp_path: Path) -> None:
    for extra in ((), ("psnr_8x$",)):
        text = script(tmp_path / "o", "phase0", "--seed-metrics", *extra)
        body = job_body(text, "phase0_seed_spread")
        assert shlex.quote(selector_regex(SELECTOR)) in body
        assert all(shlex.quote(x) in body for x in extra)
    assert re.fullmatch(selector_regex(SELECTOR), SELECTOR)
    assert re.fullmatch(selector_regex(SELECTOR), SELECTOR.removeprefix("val_"))
    assert not re.fullmatch(selector_regex(SELECTOR), SELECTOR + "_8x")


@pytest.mark.parametrize(
    ("r_raw", "r_deliv", "want"), [(0, 0, 0), (1, 2, 1), (2, 1, 1), (2, 0, 2), (0, 2, 2), (1, 1, 1)]
)
def test_fastmri_exit_reports_below_threshold_over_inconclusive(
    tmp_path: Path, r_raw: int, r_deliv: int, want: int
) -> None:
    out = tmp_path / "o"
    text = script(out, "fastmri-lines", "--arm", "arm.yaml")
    body = job_body(text, "fastmri_lines_arm")
    d = out / "fastmri_lines" / "arm"
    d.mkdir(parents=True)
    env = stub(
        tmp_path,
        "python",
        f'src=""; o=""; while [ $# -gt 0 ]; do case "$1" in --source) src=$2;; --out) o=$2;; esac; shift; done\n'
        f'if [ "$src" = raw ]; then rc={r_raw}; else rc={r_deliv}; fi\n'
        '[ $rc -ne 2 ] && echo "{}" > "$o"; exit $rc\n',
    )
    r = subprocess.run(["bash", "-c", body], env=env, capture_output=True, check=False)
    assert r.returncode == want
    assert "--max-batches 100" in body


def test_a_crashed_count_is_inconclusive_not_below_threshold(tmp_path: Path) -> None:
    out = tmp_path / "o"
    body = job_body(script(out, "fastmri-lines", "--arm", "arm.yaml"), "fastmri_lines_arm")
    env = stub(tmp_path, "python", "exit 1\n")  # a traceback exits 1 and writes nothing
    assert (
        subprocess.run(["bash", "-c", body], env=env, capture_output=True, check=False).returncode
        == 2
    )


GOOD = {
    "model": {
        "model_type": "kspace_cold_diffusion",
        "model_kwargs": {
            "reverse_sampling_mode": "single_call_dc",
            "sampler_seed": 7,
            "dc_noise_sigma_source": "committed",
        },
    },
    "validation": {"sampling": {"enable_multistep_cold": True}},
    "undersampling": {"acceleration_type": "density_nested"},
    "data": {
        "pairing": {"contrasts": ["T1", "T2"]},
        "emit_heldout_repetitions": True,
        "source": {"calibration_index_path": "c.json"},
    },
}


def test_a_complete_arm_has_nothing_missing() -> None:
    assert missing_preconditions(GOOD, calibrating=True) == []
    assert missing_preconditions(GOOD, calibrating=False) == []


def test_each_missing_precondition_is_named() -> None:
    import copy

    bad = copy.deepcopy(GOOD)
    bad["model"]["model_kwargs"]["reverse_sampling_mode"] = "replace_freeze"
    del bad["model"]["model_kwargs"]["dc_noise_sigma_source"]
    del bad["data"]["source"]
    bad["data"]["emit_heldout_repetitions"] = False
    bad["validation"]["sampling"]["enable_multistep_cold"] = False
    msg = " | ".join(missing_preconditions(bad, calibrating=True))
    for key in (
        "single_call_dc",
        "noise_sigma_source",
        "calibration_index_path",
        "emit_heldout_repetitions",
        "enable_multistep_cold",
    ):
        assert key in msg
    seedless = copy.deepcopy(GOOD)
    del seedless["model"]["model_kwargs"]["sampler_seed"]
    assert "sampler_seed" in " ".join(missing_preconditions(seedless, calibrating=False))
    assert missing_preconditions(seedless, calibrating=False, seeded=True) == []


def test_the_driver_refuses_an_arm_that_does_not_declare_stage_a(tmp_path: Path) -> None:
    arm = tmp_path / "camp" / "arm_x"
    arm.mkdir(parents=True)
    (arm / "resolved_config.json").write_text(
        json.dumps({"_declared": {"model": {"model_type": "kspace_cold_diffusion"}}})
    )
    argv = [
        "--out",
        str(tmp_path / "o"),
        "--repo",
        str(tmp_path),
        "--results-root",
        "r",
        "--dry-run",
    ]
    with pytest.raises(SystemExit, match="single_call_dc"):
        kp.build_script([*argv, "stage-a-calibrate", "--campaign-dir", "camp", "--arm", "arm_x"])
    (arm / "resolved_config.json").write_text(json.dumps({"_declared": GOOD}))
    _, lines = kp.build_script(
        [*argv, "stage-a-calibrate", "--campaign-dir", "camp", "--arm", "arm_x"]
    )
    assert "# Stage A preconditions of arm_x: declared" in lines and not any(
        "--reverse-mode" in x for x in lines
    )


def test_forwarded_flags_come_after_the_drivers_own_time(tmp_path: Path) -> None:
    text = script(tmp_path / "o", "phase2", "p25", "--arm", "a", "--", "--time", "01:00:00")
    for line in text.splitlines():
        if "--time 06:00:00" in line:
            assert line.rindex("--time 06:00:00") < line.rindex("--time 01:00:00")
