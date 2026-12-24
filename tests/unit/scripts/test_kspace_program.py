"""``scripts/kspace_filling/kspace_program.py --dry-run``: what each step would print, and what it must refuse.

Every subcommand is rendered and read back with ``shlex``: no partition, every ``sbatch`` has a
``--wrap``, dependencies point at earlier jobs, the arm lists equal the directory contents, and
the paths sit under ``--out``. Violations are planted through the pass-through flags, which must
make the driver refuse (exit 2) instead of submitting.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from tests.utils.corpus import tracked_yamls

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "kspace_filling" / "kspace_program.py"
sys.path.insert(0, str(SCRIPT.parent))
SPEC = importlib.util.spec_from_file_location("kspace_program", SCRIPT)
kp = importlib.util.module_from_spec(SPEC)
sys.modules["kspace_program"] = kp
SPEC.loader.exec_module(kp)

OUT = "/scratch/ks_out"
KS = REPO / "experiments" / "inprogress" / "kspace_filling"
ARGS = ["--out", OUT, "--repo", str(REPO), "--results-root", "res/cohort", "--dry-run"]
STEPS = {
    "preflight": ["preflight"],
    "screen": ["screen"],
    "phase0": ["phase0", "--seed-metrics", "psnr_8x$", "--adam-arm", "arm_x"],
    "p2_discover": ["phase2", "discover"],
    "p21": ["phase2", "p21", "--m4raw-val-root", "/data/val"],
    "p22": ["phase2", "p22"],
    "p23": ["phase2", "p23", "--arm", "arm_x"],
    "p24": ["phase2", "p24", "--arm", "arm_x"],
    "p25": ["phase2", "p25", "--arm", "arm_x"],
    "p25cmp": ["phase2", "p25cmp", "--arm", "arm_x", "--label", "none"],
    "memory": ["phase5-memory"],
    "zero_shot": [
        "zero-shot",
        "--port",
        "exp/port.yaml",
        "--checkpoint",
        "run/checkpoints/best.pt",
    ],
    "fastmri": [
        "fastmri-lines",
        "--arm",
        "experiments/inprogress/kspace_filling_fastmri_brain/a.yaml",
    ],
    "calibrate": ["stage-a-calibrate", "--campaign-dir", "res/camp", "--arm", "arm_x"],
    "validate": [
        "stage-a-validate",
        "--campaign-dir",
        "res/camp",
        "--arm",
        "arm_x",
        "--scoring-compute",
        '["psnr"]',
    ],
}


def render(
    *step: str, extra: tuple[str, ...] = (), capsys=None, flags: tuple[str, ...] = ()
) -> tuple[int, str]:
    code = kp.main([*ARGS, *flags, *step, *(("--", *extra) if extra else ())])
    return code, capsys.readouterr().out if capsys else ""


def sbatch_calls(script: str) -> list[list[str]]:
    """Tokens of every ``sbatch`` call: the options before ``--wrap``, then the body."""
    calls = []
    for line in script.splitlines():
        m = re.search(r"\$\(kp_slurm sbatch (.*)\)$", line)
        if m:
            calls.append(shlex.split(m.group(1)))
    assert calls or "sbatch" not in script, "the call shape changed: no sbatch call was recognised"
    return calls


@pytest.fixture(autouse=True)
def _never_submit(monkeypatch) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("a dry run must not execute anything")

    monkeypatch.setattr(subprocess, "run", refuse)


@pytest.mark.parametrize("name", sorted(STEPS))
def test_every_step_renders_a_clean_script(name: str, capsys) -> None:
    code, out = render(*STEPS[name], capsys=capsys)
    assert code == 0 and out.startswith("# kspace_program")
    for call in sbatch_calls(out):
        wrap = call.index("--wrap")
        options = call[:wrap]
        assert not [
            t for t in options if t in ("-p", "--partition") or t.startswith(("--partition=", "-p"))
        ]
        assert any(t.startswith("--output=" + OUT) for t in options)
        assert not re.search(r"\bgit\s+(pull|checkout|switch|fetch)", call[wrap + 1])
    assert not re.search(r"(?<![\w-])--force", out)


def test_guard_pulls_once_and_only_with_nothing_pending(capsys) -> None:
    _, out = render("preflight", capsys=capsys)
    lines = out.splitlines()
    pull = lines.index("  git pull --ff-only")
    assert "kp_slurm squeue -u \"$USER\" -h -t PD -o '%i %Z'" in lines[pull - 3]
    assert 'test -z "$ours"' in lines[pull - 1]
    assert sum("git pull" in line for line in lines) == 1
    assert any("= dev" in line for line in lines) and any(
        "status --porcelain" in line for line in lines
    )


def test_preflight_audits_exactly_the_arms_in_the_three_directories(capsys) -> None:
    _, out = render("preflight", capsys=capsys)
    expected = [
        p.relative_to(REPO).as_posix()
        for d in ("relaunch_c0", "phase5_transformers", "coil_agnostic")
        for p in tracked_yamls(KS / d, recursive=False)
    ]
    audit = next(c for c in sbatch_calls(out) if "kp_preflight_audit" in " ".join(c))
    body = shlex.split(
        audit[audit.index("--wrap") + 1].split("fail=0; n=0; for f in", 1)[1].split("; do", 1)[0]
    )
    assert body == expected and len(expected) > 40
    assert sum("/coil_agnostic/" in x for x in body) == 3
    assert (
        "spectramr audit --probe" in out
        and "--no-strict" not in out
        and "tests/smoke/ -v --tb=short" in out
    )


def test_preflight_gate_waits_on_both_jobs(capsys) -> None:
    _, out = render("preflight", capsys=capsys)
    gate = next(c for c in sbatch_calls(out) if "--job-name=kp_preflight_gate" in c)
    assert "--dependency=afterok:$J_preflight_smoke:$J_preflight_audit" in gate
    defined = [line.split("=", 1)[0] for line in out.splitlines() if line.startswith("J_")]
    assert defined.index("J_preflight_smoke") < defined.index("J_preflight_gate")


def test_p22_waits_on_the_axis_check(capsys) -> None:
    _, out = render("phase2", "p22", capsys=capsys)
    p22 = next(c for c in sbatch_calls(out) if "--job-name=kp_p22" in c)
    assert "--dependency=afterok:$J_p22_axis" in p22 and "--device cpu" in p22[-1]


def test_screen_checks_preflight_and_the_mde_unless_told_not_to(capsys) -> None:
    _, out = render("screen", capsys=capsys)
    assert "preflight.ok" in out and "seed_spread.json" in out
    assert (
        out.count("campaign submit experiments/campaigns/kspace_filling_m4raw_relaunch_screen.yaml")
        == 2
    )
    assert "--dry-run" in out.splitlines()[-2]
    _, out = render(
        "screen", "--skip-preflight-check", "--skip-mde-check", "--only", "a,b", capsys=capsys
    )
    assert "preflight.ok" not in out and "--only a,b" in out


def test_phase0_reads_the_three_seeds_and_the_best_checkpoint_optimizer_file(capsys) -> None:
    _, out = render(
        "phase0",
        "--seed-metrics",
        "psnr_8x$",
        "--adam-arm",
        "arm_x",
        "--step",
        "15000",
        capsys=capsys,
    )
    for seed in ("", "_seed43", "_seed44"):
        assert f"res/cohort/experiment_11_attention_none{seed}" in out
    assert (
        "--step 15000" in out
        and "res/cohort/arm_x/checkpoints/deepspeed/generator/best/*optim_states.pt" in out
    )
    # The probe, not the job's shell, expands the glob: the wrap body carries it as one quoted word.
    line = next(x for x in out.splitlines() if "kp_phase0_adam_probe" in x)
    wrap = shlex.split(line.split("=", 1)[1].removeprefix("$(").removesuffix(")"))
    pattern = "res/cohort/arm_x/checkpoints/deepspeed/generator/best/*optim_states.pt"
    assert shlex.quote(pattern) in wrap[wrap.index("--wrap") + 1]


def test_phase0_halves_run_alone_and_never_delete_each_other(capsys) -> None:
    _, out = render("phase0", "--adam-arm", "arm_x", capsys=capsys)
    assert "kp_phase0_adam_probe" in out and "seed_spread" not in out
    _, out = render("phase0", "--seed-metrics", "psnr_8x$", capsys=capsys)
    assert "kp_phase0_seed_spread" in out and "rm -f" in out and "probe_adam_state" not in out
    with pytest.raises(SystemExit, match="--seed-metrics"):
        render("phase0", capsys=capsys)


def test_phase2_uses_campaign_infer_with_merged_overrides(capsys) -> None:
    _, out = render("phase2", "p23", "--arm", "arm_x", "--legacy-t", "29", capsys=capsys)
    assert "overrides res/cohort/arm_x/resolved_config.json --judge" in out
    assert out.count("--legacy-checkpoint-timesteps 29") == 2
    assert (
        out.splitlines()[-2].endswith('--dry-run"')
        and "--time 04:00:00 --concurrency 1" in out.splitlines()[-1]
    )
    _, out = render("phase2", "p24", "--arm", "arm_x", capsys=capsys)
    assert (
        "--gain" in out and "ring_input_noise_gain" not in out
    )  # the names come from the helper, not the driver


def test_p25_dry_runs_every_mode_before_submitting_it(capsys) -> None:
    _, out = render("phase2", "p25", "--arm", "arm_x", capsys=capsys)
    for mode in kp.core.REVERSE_MODES:
        assert mode in out
    assert out.count("--dry-run") == 2 and "REFUSED" in out and "--concurrency 1" in out


def test_phase5_memory_takes_one_arm_per_architecture(capsys) -> None:
    _, out = render("phase5-memory", capsys=capsys)
    configs = re.findall(
        r"token_backbone_memory.py --config (\S+) --batch 4 --steps 5 --checkpointing on,off", out
    )
    names = [Path(c).stem for c in configs]
    assert names and not [n for n in names if re.search(r"_seed\d+$|_lr3e4", n)]
    architectures = {
        re.sub(r"(_lr3e4)?(_seed\d+)?$", "", p.stem)
        for p in tracked_yamls(KS / "phase5_transformers", recursive=False)
    }
    assert set(names) == architectures
    assert "WARNING: no --constraint" in out


def test_the_constraint_reaches_gpu_jobs_only_and_has_no_default(capsys) -> None:
    _, plain = render("preflight", capsys=capsys)
    assert "--constraint" not in plain
    _, out = render("preflight", flags=("--constraint", "v100"), capsys=capsys)
    calls = sbatch_calls(out)
    with_gpu = [c for c in calls if "--gres=gpu:1" in c]
    assert with_gpu and all("--constraint=v100" in c for c in with_gpu)
    assert not [c for c in calls if "--gres=gpu:1" not in c and "--constraint=v100" in c]


def test_fastmri_lines_runs_raw_then_delivered_under_out(capsys) -> None:
    _, out = render(*STEPS["fastmri"], "--max-batches", "50", capsys=capsys)
    assert out.index("--source raw") < out.index("--source delivered") and "--max-batches 50" in out
    d = f"{OUT}/fastmri_lines/a"
    assert (
        f"{d}/raw.json" in out
        and f"{d}/delivered.json" in out
        and "--job-name=kp_fastmri_lines_a" in out
    )


def _before_sbatch(out: str, name: str) -> str:
    """The script up to the sbatch of job ``name``: what runs on the login side before it is queued."""
    return out[: out.index(f"--job-name=kp_{name} ")]


def _rm_paths(text: str) -> list[str]:
    return [
        t for line in text.splitlines() if line.startswith("rm -f ") for t in shlex.split(line)[2:]
    ]


@pytest.mark.parametrize(
    ("step", "job", "own"),
    [
        ("p21", "p21", [f"{OUT}/p2/p21_T1.json", f"{OUT}/p2/p21_T2.json"]),
        ("p22", "p22_axis", [f"{OUT}/p2/p22/p22_summary.json"]),
        (
            "fastmri",
            "fastmri_lines_a",
            [f"{OUT}/fastmri_lines/a/raw.json", f"{OUT}/fastmri_lines/a/delivered.json"],
        ),
    ],
)
def test_a_step_deletes_only_its_own_artifacts_before_it_is_queued(capsys, step, job, own) -> None:
    _, out = render(*STEPS[step], capsys=capsys)
    assert sorted(_rm_paths(_before_sbatch(out, job))) == sorted(own)
    assert sorted(_rm_paths(out)) == sorted(own)


def test_phase5_memory_deletes_each_named_arms_json_and_never_a_sibling(capsys) -> None:
    arm = tracked_yamls(KS / "phase5_transformers", recursive=False)[0].relative_to(REPO).as_posix()
    stem = Path(arm).stem
    _, out = render("phase5-memory", "--arms", arm, capsys=capsys)
    assert _rm_paths(_before_sbatch(out, f"mem_{stem}")) == [f"{OUT}/phase5_memory/mem_{stem}.json"]
    _, every = render("phase5-memory", capsys=capsys)
    assert all(re.fullmatch(rf"{OUT}/phase5_memory/mem_[^/*]+\.json", p) for p in _rm_paths(every))


def test_zero_shot_line_reports_never_share_the_fastmri_lines_directory(capsys) -> None:
    _, zs = render(*STEPS["zero_shot"], capsys=capsys)
    _, fl = render("fastmri-lines", "--arm", "exp/port.yaml", capsys=capsys)
    zs_body = sbatch_calls(zs)[1][-1]
    assert f"{OUT}/zero_shot/lines/port/raw.json" in zs_body and "fastmri_lines" not in zs_body
    assert f"{OUT}/fastmri_lines/port/raw.json" in fl


def test_stage_a_calibrate_and_validate_chain_by_artifact_not_dependency(capsys) -> None:
    _, cal = render(*STEPS["calibrate"], capsys=capsys)
    assert "--calibrate-residual" in cal and "--dependency" not in cal
    assert "--reverse-mode" not in cal  # --calibrate-residual refuses it; the arm declares the mode
    _, val = render(
        *STEPS["validate"], "--ensemble-samples", "3", "--sampler-seed", "7", capsys=capsys
    )
    assert (
        "residual_calibration.json" in val
        and "-O validation.sampling.residual.mode=calibrated_gaussian" in val
    )
    assert (
        "ensemble_samples=3" in val
        and "sampler_seed=7" in val
        and "'validation.scoring.compute=[\"psnr\"]'" in val
    )


def test_stage_a_validate_refuses_a_scoring_list_that_is_not_a_list() -> None:
    with pytest.raises(SystemExit):
        kp.main(
            [
                *ARGS,
                "stage-a-validate",
                "--campaign-dir",
                "c",
                "--arm",
                "a",
                "--scoring-compute",
                '"psnr"',
            ]
        )


@pytest.mark.parametrize(
    "argv", [["phase2", "p23"], ["phase2", "all"], ["phase2", "p25cmp"], ["phase2", "p21"]]
)
def test_phase2_steps_that_need_an_arm_or_a_root_refuse_without_one(
    argv: list[str], monkeypatch
) -> None:
    monkeypatch.delenv(kp.ENV_VAL_ROOT, raising=False)
    with pytest.raises(SystemExit):
        kp.main([*ARGS, *argv])


def test_there_is_no_default_output_directory(monkeypatch) -> None:
    monkeypatch.delenv(kp.ENV_OUT, raising=False)
    with pytest.raises(SystemExit, match="--out"):
        kp.main(["--dry-run", "preflight"])


@pytest.mark.parametrize("extra", [("--partition=gpu",), ("-p", "gpu"), ("--partition", "gpu")])
def test_a_partition_passed_through_makes_the_driver_refuse(extra: tuple[str, ...], capsys) -> None:
    code = kp.main([*ARGS, "preflight", "--", *extra])
    captured = capsys.readouterr()
    assert code == 2 and captured.out == "" and "partition" in captured.err


def test_a_partition_slurm_key_passed_to_a_submitter_is_refused(capsys) -> None:
    code = kp.main([*ARGS, "screen", "--", "--slurm", "partition=gpu"])
    assert code == 2 and "partition" in capsys.readouterr().err


def test_flags_the_driver_does_not_own_are_forwarded_verbatim(capsys) -> None:
    _, out = render("preflight", extra=("--mail-type=END", "--exclude=node-9"), capsys=capsys)
    assert all("--mail-type=END" in c and "--exclude=node-9" in c for c in sbatch_calls(out))
    _, out = render("screen", extra=("--fresh",), capsys=capsys)
    assert out.splitlines()[-1].endswith("relaunch_screen.yaml --fresh")


def test_a_real_run_writes_the_script_under_out_and_runs_it(tmp_path: Path, monkeypatch) -> None:
    seen: list[list[str]] = []
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, check: seen.append(cmd) or subprocess.CompletedProcess(cmd, 0),
    )
    out = tmp_path / "o"
    assert (
        kp.main(["--out", str(out), "--repo", str(REPO), "--results-root", "r", "preflight"]) == 0
    )
    script = out / "preflight.sh"
    assert seen == [["bash", str(script)]] and "sbatch" in script.read_text()


def test_zero_shot_chains_manifest_then_line_gate_then_one_gpu_run(capsys) -> None:
    _, out = render(*STEPS["zero_shot"], flags=("--constraint", "v100"), capsys=capsys)
    calls = sbatch_calls(out)
    names = [next(t for t in c if t.startswith("--job-name=")) for c in calls]
    assert names == ["--job-name=kp_zs_manifest", "--job-name=kp_zs_lines", "--job-name=kp_zs_run"]
    manifest, lines, run = calls
    assert "--dependency=afterok:$J_zs_manifest" in lines
    assert "--dependency=afterok:$J_zs_lines" in run
    assert "--gres=gpu:1" in run and "--constraint=v100" in run
    assert "--gres=gpu:1" not in manifest + lines
    for call in calls:
        assert call[call.index("--wrap") + 1].startswith("cd ")
    body = run[run.index("--wrap") + 1]
    assert "source .venv/bin/activate" in body and "export PYTHONPATH=src" in body
    assert "--resume run/checkpoints/best.pt" in body and "train-distributed" in body
    assert "count_acquired_lines.py --arm exp/port.yaml" in lines[lines.index("--wrap") + 1]


def test_zero_shot_can_skip_an_existing_manifest(capsys) -> None:
    _, out = render(*STEPS["zero_shot"], "--skip-manifest", capsys=capsys)
    calls = sbatch_calls(out)
    assert len(calls) == 2 and not any(t.startswith("--dependency") for t in calls[0])


def _run_with_world_size(tmp_path: Path, world: int) -> str:
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    (run / "provenance.json").write_text(json.dumps({"topology": {"world_size": world}}))
    return str(run / "checkpoints" / "best.pt")


def test_zero_shot_accepts_a_one_rank_source_run(tmp_path: Path, capsys) -> None:
    ckpt = _run_with_world_size(tmp_path, 1)
    code, out = render("zero-shot", "--port", "exp/port.yaml", "--checkpoint", ckpt, capsys=capsys)
    assert code == 0 and "kp_zs_run" in out


def test_zero_shot_refuses_a_multi_rank_source_run_before_submitting(tmp_path: Path) -> None:
    ckpt = _run_with_world_size(tmp_path, 4)
    port = tmp_path / "port.yaml"
    port.write_text("checkpoint: {}\n")
    with pytest.raises(SystemExit, match="world_size=4"):
        kp.main(
            [
                *ARGS[:3],
                str(tmp_path),
                *ARGS[4:],
                "zero-shot",
                "--port",
                "port.yaml",
                "--checkpoint",
                ckpt,
            ]
        )
    port.write_text("checkpoint: {allow_world_size_change: true}\n")
    assert (
        kp.main(
            [
                *ARGS[:3],
                str(tmp_path),
                *ARGS[4:],
                "zero-shot",
                "--port",
                "port.yaml",
                "--checkpoint",
                ckpt,
            ]
        )
        == 0
    )


def test_zero_shot_refuses_an_unreadable_topology_outside_a_dry_run(tmp_path: Path) -> None:
    from argparse import Namespace

    import program_steps
    from program_core import Ctx

    ctx = Ctx(repo=str(tmp_path), out=str(tmp_path / "o"))
    with pytest.raises(SystemExit, match="cannot tell"):
        program_steps._topology_lines(ctx, Namespace(checkpoint="/nowhere/best.pt", port="p.yaml"))
