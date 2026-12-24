"""``campaign infer`` is reachable from the parser and from the per-task dispatcher."""

from __future__ import annotations

import json
from typing import Any

import pytest

import spectramr.cli.manifest_dispatch as md
from spectramr.cli.inference_dispatch import checkpoint_for_task, inference_verb_args

SKIP_VALIDATION = "training.test_pass_only=true"


def test_the_subcommand_is_registered_with_its_flags():
    from spectramr.cli.app import build_parser

    args = build_parser().parse_args(
        ["campaign", "infer", "/c", "--only", "a", "--force", "--dry-run"]
    )
    assert (args.campaign_action, args.only, args.force, args.dry_run) == (
        "infer",
        ["a"],
        True,
        True,
    )
    assert callable(args.func)


def test_a_task_reads_its_own_checkpoint_line(tmp_path):
    f = tmp_path / "c.txt"
    f.write_text("/a/best.safetensors\n/b/best.safetensors\n")
    assert checkpoint_for_task(f, 1) == "/b/best.safetensors"
    with pytest.raises(IndexError, match="no checkpoint for task 2"):
        checkpoint_for_task(f, 2)


def test_inference_flags_name_the_checkpoint_and_its_frozen_config():
    assert inference_verb_args("/x/best.safetensors") == [
        "--validate-only",
        "--resume",
        "/x/best.safetensors",
        "--frozen-config",
    ]


def _dispatch(tmp_path, ckpt):
    cfg = tmp_path / "arm.yaml"
    cfg.write_text(
        "training:\n  max_iterations: 10\n  output_dir: experiments/results/edited\n"
        "metrics:\n  output_dir: experiments/results/edited/metrics\nparallel:\n  strategy: none\n"
    )
    (tmp_path / "m.txt").write_text(f"{cfg}\n")
    (tmp_path / "c.txt").write_text(f"{ckpt}\n")
    return md.main(
        [
            "--manifest",
            str(tmp_path / "m.txt"),
            "--index",
            "0",
            "--output-base",
            "/camp",
            "--inference-checkpoints",
            str(tmp_path / "c.txt"),
            "--dry-run",
            "--no-audit",
        ]
    )


def test_dispatch_routes_into_the_inference_dir_and_grades_the_listed_checkpoint(tmp_path, capsys):
    run = tmp_path / "camp" / "arm"
    (run / "checkpoints").mkdir(parents=True)
    # The run's frozen config, routed at train time; the YAML above was edited since.
    (run / "resolved_config.json").write_text(
        json.dumps(
            {
                "_declared": {
                    "training": {"output_dir": "/camp/arm"},
                    "metrics": {"output_dir": "/camp/arm/metrics"},
                }
            }
        )
    )
    ckpt = run / "checkpoints" / "best.safetensors"
    rc = _dispatch(tmp_path, ckpt)
    out = capsys.readouterr().out
    assert rc == 0
    assert "training.output_dir=/camp/arm/inference" in out
    # Rebased from the frozen config, so the pass never writes into the training run's metrics.
    assert "metrics.output_dir=/camp/arm/inference/metrics" in out
    assert f"--validate-only --resume {ckpt} --frozen-config" in out
    assert "if-present" not in out


def test_dispatch_refuses_a_checkpoint_whose_run_froze_no_config(tmp_path, capsys):
    (tmp_path / "run" / "checkpoints").mkdir(parents=True)
    rc = _dispatch(tmp_path, tmp_path / "run" / "checkpoints" / "best.safetensors")
    assert rc == 1
    assert "resolved_config.json" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [["--prod"], ["--resume"], ["--train-iters", "5"]])
def test_inference_mode_refuses_training_knobs(tmp_path, extra):
    (tmp_path / "m.txt").write_text("x.yaml\n")
    (tmp_path / "c.txt").write_text("c\n")
    rc = md.main(
        [
            "--manifest",
            str(tmp_path / "m.txt"),
            "--index",
            "0",
            "--output-base",
            "/camp",
            "--inference-checkpoints",
            str(tmp_path / "c.txt"),
            "--dry-run",
            *extra,
        ]
    )
    assert rc == 2


def test_inference_mode_needs_an_output_base(tmp_path):
    (tmp_path / "m.txt").write_text("x.yaml\n")
    (tmp_path / "c.txt").write_text("c\n")
    assert (
        md.main(
            [
                "--manifest",
                str(tmp_path / "m.txt"),
                "--index",
                "0",
                "--inference-checkpoints",
                str(tmp_path / "c.txt"),
                "--dry-run",
            ]
        )
        == 2
    )


def _args(campaign, **kw):
    import argparse

    base = {
        "campaign_dir": campaign,
        "base_dir": campaign,
        "only": [],
        "force": False,
        "concurrency": None,
        "slurm": [],
        "time": None,
        "dry_run": True,
        "check": False,
        "rtol": 1e-3,
        "atol": 1e-6,
    }
    return argparse.Namespace(**{**base, **kw})


def _campaign(tmp_path, arms):
    from spectramr.infrastructure.orchestration.campaign_state import CampaignState
    from spectramr.infrastructure.orchestration.campaign_status import ExperimentStatus

    exps = []
    for stem, has_ckpt in arms:
        (tmp_path / f"{stem}.yaml").write_text("x: 1\n")
        ck = tmp_path / stem / "checkpoints"
        ck.mkdir(parents=True)
        (tmp_path / stem / "test_metrics.json").write_text('{"manifest": "t.json"}')
        (tmp_path / stem / "resolved_config.json").write_text('{"_declared": {"x": 1}}')
        if has_ckpt:
            (ck / "best.safetensors").write_bytes(b"x")
        exps.append(
            ExperimentStatus(
                name=stem,
                config_path=str(tmp_path / f"{stem}.yaml"),
                output_dir=f"/c/{stem}",
                status="completed",
            )
        )
    CampaignState(campaign_name="c", campaign_dir=str(tmp_path), experiments=exps).save()


def test_a_partial_request_is_refused_before_anything_is_submitted(tmp_path, monkeypatch):
    from spectramr.cli.campaign_infer import campaign_infer
    from spectramr.infrastructure.orchestration import campaign_inference as ci

    _campaign(tmp_path, [("a", True), ("b", False)])
    monkeypatch.setattr(
        ci, "submit_inference", lambda *a, **k: pytest.fail("submitted a partial array")
    )
    assert campaign_infer(_args(tmp_path)) == 1


def test_only_asks_for_a_subset_explicitly(tmp_path, monkeypatch):
    from spectramr.cli.campaign_infer import campaign_infer
    from spectramr.infrastructure.orchestration import campaign_inference as ci

    _campaign(tmp_path, [("a", True), ("b", False)])
    sent = {}
    monkeypatch.setattr(ci, "submit_inference", lambda plans, *a, **k: sent.update(n=len(plans)))
    assert campaign_infer(_args(tmp_path, only=["a"])) == 0 and sent["n"] == 1


def test_check_stamps_a_verdict_the_report_names(tmp_path):
    import json

    from spectramr.cli.campaign_infer import campaign_infer
    from spectramr.core.run_artifacts import read_parity

    _campaign(tmp_path, [("a", True)])
    (tmp_path / "a" / "inference").mkdir()
    (tmp_path / "a" / "final_eval.json").write_text(json.dumps({"psnr": {"s/0": 25.0}}))
    (tmp_path / "a" / "inference" / "final_eval.json").write_text(
        json.dumps({"psnr": {"s/0": 26.0}})
    )
    assert campaign_infer(_args(tmp_path, check=True)) == 1
    assert read_parity(tmp_path / "a") == "mismatch"


# ── --legacy-checkpoint-timesteps: an unstamped checkpoint's ladder, asserted per command ──

LEGACY_OVERRIDE = "model.model_kwargs.legacy_checkpoint_timesteps=29"


@pytest.mark.parametrize(
    "verb",
    [
        ["campaign", "infer", "/c"],
        ["infer", "--checkpoint", "/x/best.pt"],
        ["predict", "--model", "/x/best.pt", "--input", "/in"],
        ["export", "--model", "/x/best.pt", "--config", "/x/arm.yaml"],
        ["campaign", "evaluate", "/c"],
        ["campaign", "watch", "/c"],
    ],
)
def test_every_inference_verb_takes_the_flag_as_a_positive_int(verb):
    from spectramr.cli.app import build_parser

    parser = build_parser()
    assert parser.parse_args(verb).legacy_checkpoint_timesteps is None
    assert parser.parse_args([*verb, "--legacy-checkpoint-timesteps", "29"]).legacy_checkpoint_timesteps == 29
    for bad in ("0", "-1", "29.0", "x"):
        with pytest.raises(SystemExit):
            parser.parse_args([*verb, "--legacy-checkpoint-timesteps", bad])


def _ladder_campaign(tmp_path, ladders: dict[str, int | None]):
    _campaign(tmp_path, [(stem, True) for stem in ladders])
    for stem, T in ladders.items():
        kw = {} if T is None else {"timesteps": T}
        (tmp_path / stem / "resolved_config.json").write_text(
            json.dumps({"_declared": {"model": {"model_kwargs": kw}}})
        )


def test_campaign_infer_forwards_the_assertion_for_the_arms_on_that_ladder(tmp_path, monkeypatch):
    from spectramr.cli.campaign_infer import campaign_infer
    from spectramr.infrastructure.orchestration import campaign_inference as ci

    _ladder_campaign(tmp_path, {"a": 29, "b": 29})
    sent = {}
    monkeypatch.setattr(ci, "submit_inference", lambda plans, *a, **k: sent.update(k, n=len(plans)))
    assert campaign_infer(_args(tmp_path, legacy_checkpoint_timesteps=29)) == 0
    assert (sent["n"], sent["legacy_checkpoint_timesteps"]) == (2, 29)


@pytest.mark.parametrize(("other", "why"), [(35, "declares T=35"), (None, "declare no timesteps")])
def test_an_arm_on_another_ladder_fails_loudly_by_name(tmp_path, monkeypatch, capsys, other, why):
    from spectramr.cli.campaign_infer import campaign_infer
    from spectramr.infrastructure.orchestration import campaign_inference as ci

    _ladder_campaign(tmp_path, {"a": 29, "b": other})
    monkeypatch.setattr(
        ci, "submit_inference", lambda *a, **k: pytest.fail("submitted a partial array")
    )
    assert campaign_infer(_args(tmp_path, legacy_checkpoint_timesteps=29)) == 1
    out = capsys.readouterr().out
    assert "b: SKIP --legacy-checkpoint-timesteps 29:" in out and why in out
    assert "a: SKIP" not in out


def test_an_arm_declaring_the_horizon_only_in_training_diffusion_is_checked_against_it(
    tmp_path, monkeypatch, capsys
):
    """A run without the model_kwargs copy carries its T in training.diffusion.timesteps."""
    from spectramr.cli.campaign_infer import campaign_infer
    from spectramr.infrastructure.orchestration import campaign_inference as ci

    _ladder_campaign(tmp_path, {"a": 29, "b": None})
    (tmp_path / "b" / "resolved_config.json").write_text(
        json.dumps({"_declared": {"training": {"diffusion": {"timesteps": 35}}}})
    )
    monkeypatch.setattr(
        ci, "submit_inference", lambda *a, **k: pytest.fail("submitted a partial array")
    )
    assert campaign_infer(_args(tmp_path, legacy_checkpoint_timesteps=29)) == 1
    assert "b: SKIP --legacy-checkpoint-timesteps 29:" in capsys.readouterr().out


def test_the_flag_is_refused_with_check(tmp_path):
    from spectramr.cli.campaign_infer import campaign_infer

    _ladder_campaign(tmp_path, {"a": 29})
    assert campaign_infer(_args(tmp_path, check=True, legacy_checkpoint_timesteps=29)) == 1


def test_submit_freezes_the_override_for_every_task_and_stamps_it(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from spectramr.infrastructure.orchestration import campaign_inference as ci

    _ladder_campaign(tmp_path, {"a": 29})
    seen = {}
    monkeypatch.setattr(ci, "write_snapshot", lambda *a, **k: tmp_path / "a.yaml")
    monkeypatch.setattr(
        ci,
        "_campaign_config",
        lambda *a: SimpleNamespace(
            slurm_defaults=SimpleNamespace(model_dump=lambda: {}), array_concurrency=1
        ),
    )
    monkeypatch.setattr(
        ci.SLURMBackend,
        "generate_array_job_script",
        staticmethod(lambda **kw: seen.update(kw) or "#!/bin/bash\n"),
    )
    monkeypatch.setattr(ci.SLURMBackend, "submit_job", lambda self, script: 123)
    plans = ci.plan_inference(tmp_path, tmp_path, legacy_checkpoint_timesteps=29)
    assert ci.submit_inference(plans, tmp_path, tmp_path, legacy_checkpoint_timesteps=29) == 123
    assert seen["overrides_file_text"] == f"{LEGACY_OVERRIDE}\n{SKIP_VALIDATION}\n"
    assert (tmp_path / ci.OVERRIDES).read_text() == f"{LEGACY_OVERRIDE}\n{SKIP_VALIDATION}\n"
    state = json.loads((tmp_path / ci.STATE).read_text())
    assert state["legacy_checkpoint_timesteps"] == 29


def test_the_task_hands_the_override_to_train(tmp_path, capsys):
    run = tmp_path / "camp" / "arm"
    (run / "checkpoints").mkdir(parents=True)
    (run / "resolved_config.json").write_text(json.dumps({"_declared": {"training": {}}}))
    (tmp_path / "o.txt").write_text(LEGACY_OVERRIDE + "\n")
    cfg = tmp_path / "arm.yaml"
    cfg.write_text("training:\n  max_iterations: 10\nparallel:\n  strategy: none\n")
    (tmp_path / "m.txt").write_text(f"{cfg}\n")
    (tmp_path / "c.txt").write_text(f"{run / 'checkpoints' / 'best.safetensors'}\n")
    rc = md.main(
        [
            "--manifest", str(tmp_path / "m.txt"), "--index", "0", "--output-base", "/camp",
            "--inference-checkpoints", str(tmp_path / "c.txt"),
            "--overrides-file", str(tmp_path / "o.txt"), "--dry-run", "--no-audit",
        ]
    )
    assert rc == 0
    assert f"--override {LEGACY_OVERRIDE}" in capsys.readouterr().out


def test_the_real_array_script_hands_every_task_the_frozen_override(tmp_path, monkeypatch):
    """No double for the script generator: the --overrides-file must reach manifest_dispatch."""
    from types import SimpleNamespace

    from spectramr.infrastructure.orchestration import campaign_inference as ci

    _ladder_campaign(tmp_path, {"a": 29})
    monkeypatch.setattr(ci, "write_snapshot", lambda *a, **k: tmp_path / "a.yaml")
    monkeypatch.setattr(
        ci,
        "_campaign_config",
        lambda *a: SimpleNamespace(
            slurm_defaults=SimpleNamespace(model_dump=lambda: {"account": "acct"}),
            array_concurrency=1,
        ),
    )
    scripts = []
    monkeypatch.setattr(ci.SLURMBackend, "submit_job", lambda self, script: scripts.append(script) or 7)
    plans = ci.plan_inference(tmp_path, tmp_path, legacy_checkpoint_timesteps=29)
    ci.submit_inference(plans, tmp_path, tmp_path, legacy_checkpoint_timesteps=29)
    assert "--overrides-file" in scripts[0] and LEGACY_OVERRIDE in scripts[0]
    plans = ci.plan_inference(tmp_path, tmp_path, force=True)
    ci.submit_inference(plans, tmp_path, tmp_path)
    assert SKIP_VALIDATION in scripts[1]
    ci.submit_inference(plans, tmp_path, tmp_path, with_validation=True)
    assert SKIP_VALIDATION not in scripts[2] and "training.test_pass_only=false" in scripts[2]


def test_campaign_evaluation_resolves_each_arm_with_the_asserted_ladder(monkeypatch, tmp_path):
    """The evaluator's settings carry the flag; the checkpoint's own record is read at load."""
    from types import SimpleNamespace

    import spectramr.core.compute_device as cd
    import spectramr.infrastructure.orchestration.campaign_evaluator as ev

    seen = {}

    def resolve(config, ckpt, **kw):
        seen.update(kw)
        raise RuntimeError("stop")

    monkeypatch.setattr(ev, "resolve_inference_settings", resolve)
    monkeypatch.setattr(cd, "resolve_torch_device", lambda *a, **k: SimpleNamespace(device="cpu"))
    evaluator = ev.CampaignEvaluator(legacy_checkpoint_timesteps=29)
    with pytest.raises(RuntimeError, match="stop"):
        evaluator._run_single_inference("/x/best.pt", "/x/arm.yaml", "/x/m.txt", str(tmp_path))
    assert seen == {"legacy_checkpoint_timesteps": 29, "pe_gap_rule": None}


def test_export_resolves_its_settings_with_the_asserted_ladder(monkeypatch):
    import argparse

    import spectramr.infrastructure.validation.inference_settings as inf
    from spectramr.cli.commands import export as export_cmd

    seen = {}

    def resolve(config, ckpt, **kw):
        seen.update(kw)
        raise RuntimeError("stop")

    monkeypatch.setattr(inf, "resolve_inference_settings", resolve)
    args = argparse.Namespace(
        model="/x/best.pt", config="/x/arm.yaml", format="onnx", legacy_checkpoint_timesteps=29
    )
    export_cmd.export(args)
    assert seen == {"legacy_checkpoint_timesteps": 29, "pe_gap_rule": None}


# ── --pe-gap-rule: the rule an old checkpoint's pe_gap plane is rebuilt with ──

PE_GAP_OVERRIDE = "model.model_kwargs.kspace_pe_gap_rule=column"


def test_the_cli_choices_are_the_generator_rules():
    from spectramr.cli.inference_dispatch import PE_GAP_RULE_CHOICES
    from spectramr.models.generators.kspace_geometry_stamp import PE_GAP_RULES

    assert PE_GAP_RULE_CHOICES == PE_GAP_RULES


@pytest.mark.parametrize(
    "verb",
    [
        ["campaign", "infer", "/c"],
        ["infer", "--checkpoint", "/x/best.pt"],
        ["predict", "--model", "/x/best.pt", "--input", "/in"],
        ["export", "--model", "/x/best.pt", "--config", "/x/arm.yaml"],
        ["campaign", "evaluate", "/c"],
        ["campaign", "watch", "/c"],
    ],
)
def test_every_inference_verb_takes_the_pe_gap_rule_as_a_choice(verb):
    from spectramr.cli.app import build_parser

    parser = build_parser()
    assert parser.parse_args(verb).pe_gap_rule is None
    for rule in ("family", "column"):
        assert parser.parse_args([*verb, "--pe-gap-rule", rule]).pe_gap_rule == rule
    for bad in ("row", "Column", ""):
        with pytest.raises(SystemExit):
            parser.parse_args([*verb, "--pe-gap-rule", bad])


def _pe_gap_campaign(tmp_path, models: dict[str, str]):
    _campaign(tmp_path, [(stem, True) for stem in models])
    for stem, model_type in models.items():
        (tmp_path / stem / "resolved_config.json").write_text(
            json.dumps({"_declared": {"model": {"model_type": model_type, "model_kwargs": {}}}})
        )


def test_campaign_infer_forwards_the_pe_gap_rule(tmp_path, monkeypatch):
    from spectramr.cli.campaign_infer import campaign_infer
    from spectramr.infrastructure.orchestration import campaign_inference as ci

    _pe_gap_campaign(tmp_path, {"a": "kspace_cold_diffusion", "b": "kspace_cold_diffusion"})
    sent = {}
    monkeypatch.setattr(ci, "submit_inference", lambda plans, *a, **k: sent.update(k, n=len(plans)))
    assert campaign_infer(_args(tmp_path, pe_gap_rule="column")) == 0
    assert (sent["n"], sent["pe_gap_rule"]) == (2, "column")


def test_an_arm_without_a_pe_gap_plane_fails_loudly_by_name(tmp_path, monkeypatch, capsys):
    from spectramr.cli.campaign_infer import campaign_infer
    from spectramr.infrastructure.orchestration import campaign_inference as ci

    _pe_gap_campaign(tmp_path, {"a": "kspace_cold_diffusion", "b": "standard_unet"})
    monkeypatch.setattr(
        ci, "submit_inference", lambda *a, **k: pytest.fail("submitted a partial array")
    )
    assert campaign_infer(_args(tmp_path, pe_gap_rule="column")) == 1
    out = capsys.readouterr().out
    assert "b: SKIP --pe-gap-rule column:" in out and "builds no pe_gap plane" in out
    assert "a: SKIP" not in out


def test_the_pe_gap_rule_is_refused_with_check(tmp_path):
    from spectramr.cli.campaign_infer import campaign_infer

    _pe_gap_campaign(tmp_path, {"a": "kspace_cold_diffusion"})
    assert campaign_infer(_args(tmp_path, check=True, pe_gap_rule="column")) == 1


@pytest.mark.parametrize("with_legacy", [False, True])
def test_submit_freezes_the_pe_gap_override_beside_the_legacy_one(tmp_path, monkeypatch, with_legacy):
    from types import SimpleNamespace

    from spectramr.infrastructure.orchestration import campaign_inference as ci

    _ladder_campaign(tmp_path, {"a": 29})
    model = {"model_type": "kspace_cold_diffusion", "model_kwargs": {"timesteps": 29}}
    (tmp_path / "a" / "resolved_config.json").write_text(json.dumps({"_declared": {"model": model}}))
    seen = {}
    monkeypatch.setattr(ci, "write_snapshot", lambda *a, **k: tmp_path / "a.yaml")
    monkeypatch.setattr(
        ci,
        "_campaign_config",
        lambda *a: SimpleNamespace(
            slurm_defaults=SimpleNamespace(model_dump=lambda: {}), array_concurrency=1
        ),
    )
    monkeypatch.setattr(
        ci.SLURMBackend,
        "generate_array_job_script",
        staticmethod(lambda **kw: seen.update(kw) or "#!/bin/bash\n"),
    )
    monkeypatch.setattr(ci.SLURMBackend, "submit_job", lambda self, script: 123)
    legacy = 29 if with_legacy else None
    plans = ci.plan_inference(
        tmp_path, tmp_path, legacy_checkpoint_timesteps=legacy, pe_gap_rule="column"
    )
    assert ci.submit_inference(
        plans, tmp_path, tmp_path, legacy_checkpoint_timesteps=legacy, pe_gap_rule="column"
    ) == 123
    expected = ([LEGACY_OVERRIDE] if with_legacy else []) + [PE_GAP_OVERRIDE]
    assert seen["overrides_file_text"] == "\n".join([*expected, SKIP_VALIDATION]) + "\n"
    assert (tmp_path / ci.OVERRIDES).read_text() == "\n".join([*expected, SKIP_VALIDATION]) + "\n"
    state = json.loads((tmp_path / ci.STATE).read_text())
    assert (state["pe_gap_rule"], state["legacy_checkpoint_timesteps"]) == ("column", legacy)


def test_campaign_evaluation_resolves_each_arm_with_the_pe_gap_rule(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import spectramr.core.compute_device as cd
    import spectramr.infrastructure.orchestration.campaign_evaluator as ev

    seen = {}

    def resolve(config, ckpt, **kw):
        seen.update(kw)
        raise RuntimeError("stop")

    monkeypatch.setattr(ev, "resolve_inference_settings", resolve)
    monkeypatch.setattr(cd, "resolve_torch_device", lambda *a, **k: SimpleNamespace(device="cpu"))
    evaluator = ev.CampaignEvaluator(pe_gap_rule="column")
    with pytest.raises(RuntimeError, match="stop"):
        evaluator._run_single_inference("/x/best.pt", "/x/arm.yaml", "/x/m.txt", str(tmp_path))
    assert seen == {"legacy_checkpoint_timesteps": None, "pe_gap_rule": "column"}


def test_export_resolves_its_settings_with_the_pe_gap_rule(monkeypatch):
    import argparse

    import spectramr.infrastructure.validation.inference_settings as inf
    from spectramr.cli.commands import export as export_cmd

    seen = {}

    def resolve(config, ckpt, **kw):
        seen.update(kw)
        raise RuntimeError("stop")

    monkeypatch.setattr(inf, "resolve_inference_settings", resolve)
    args = argparse.Namespace(
        model="/x/best.pt", config="/x/arm.yaml", format="onnx", pe_gap_rule="column"
    )
    export_cmd.export(args)
    assert seen == {"legacy_checkpoint_timesteps": None, "pe_gap_rule": "column"}


# ── --reverse-mode / --reverse-observed-input: one checkpoint graded under another reverse loop ──

REVERSE_MODE_OVERRIDE = "model.model_kwargs.reverse_sampling_mode=replace_freeze_dc_t0"
REVERSE_OBS_OVERRIDE = "model.model_kwargs.reverse_observed_input=measurement"
KEYED = "reverse_replace_freeze_dc_t0_measurement"


@pytest.mark.parametrize(
    "verb",
    [
        ["campaign", "infer", "/c"],
        ["infer", "--checkpoint", "/x/best.pt"],
        ["predict", "--model", "/x/best.pt", "--input", "/in"],
    ],
)
def test_every_inference_verb_takes_the_reverse_flags_as_choices(verb):
    from spectramr.cli.app import build_parser

    parser = build_parser()
    args = parser.parse_args(verb)
    assert (args.reverse_mode, args.reverse_observed_input) == (None, None)
    args = parser.parse_args(
        [*verb, "--reverse-mode", "replace_freeze_dc_t0", "--reverse-observed-input", "measurement"]
    )
    assert (args.reverse_mode, args.reverse_observed_input) == ("replace_freeze_dc_t0", "measurement")
    for bad in (["--reverse-mode", "bogus"], ["--reverse-observed-input", "raw"]):
        with pytest.raises(SystemExit):
            parser.parse_args([*verb, *bad])


def _reverse_campaign(tmp_path, stems=("a",)):
    """Arms whose frozen settings rebuild: the override is checked against the full settings."""
    import pathlib

    import yaml

    import spectramr.config.schemas as schemas
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.validation.resolved_config_writer import write_resolved_config

    _campaign(tmp_path, [(stem, True) for stem in stems])
    ref = pathlib.Path(schemas.__file__).parent / "templates" / "v1.0_reference.yaml"
    raw = yaml.safe_load(ref.read_text())
    raw["model"].update(model_type="kspace_cold_diffusion", model_kwargs={})
    raw.setdefault("physics", {}).setdefault("data_consistency", {})["method"] = "noise_adaptive"
    raw["training"]["diffusion"]["sampler"] = "cold_mri"
    arm = tmp_path / "reverse_arm.yaml"
    arm.write_text(yaml.safe_dump(raw))
    for stem in stems:
        write_resolved_config(tmp_path / stem, TrainingSettings.from_yaml(str(arm)), run_id="t")


def test_the_reverse_flags_are_refused_with_check(tmp_path):
    from spectramr.cli.campaign_infer import campaign_infer

    _reverse_campaign(tmp_path)
    assert campaign_infer(_args(tmp_path, check=True, reverse_mode="replace_freeze_dc")) == 1
    assert campaign_infer(
        _args(tmp_path, check=True, reverse_mode="replace_freeze_dc", reverse_observed_input="state")
    ) == 1


def _done(path):
    path.mkdir(parents=True)
    (path / "final_eval.json").write_text("{}")


@pytest.mark.parametrize(
    ("existing", "mode", "obs"),
    [
        ("inference", "replace_freeze_dc_t0", "measurement"),
        (f"inference/{KEYED}", None, None),
        (f"inference/{KEYED}", "replace_freeze_dc_t0", None),
        ("inference/reverse_single_call_dc", "replace_freeze_dc_t0", "measurement"),
    ],
    ids=["default_vs_mode", "mode_vs_default", "obs_vs_no_obs", "mode_vs_mode"],
)
def test_one_mode_s_result_does_not_mark_another_done(tmp_path, existing, mode, obs):
    from spectramr.infrastructure.orchestration import campaign_inference as ci

    _reverse_campaign(tmp_path)
    _done(tmp_path / "a" / existing)
    (plan,) = ci.plan_inference(tmp_path, tmp_path, reverse_mode=mode, reverse_observed_input=obs)
    assert plan.skip_reason is None and not plan.already_done
    assert plan.checkpoint is not None


def test_a_mode_s_own_result_marks_it_done(tmp_path):
    from spectramr.infrastructure.orchestration import campaign_inference as ci

    _reverse_campaign(tmp_path)
    _done(tmp_path / "a" / "inference" / KEYED)
    (plan,) = ci.plan_inference(
        tmp_path, tmp_path, reverse_mode="replace_freeze_dc_t0", reverse_observed_input="measurement"
    )
    assert plan.already_done and f"inference/{KEYED}/ already holds" in plan.skip_reason


def test_an_arm_that_cannot_run_the_mode_fails_loudly_by_name(tmp_path, monkeypatch, capsys):
    from spectramr.cli.campaign_infer import campaign_infer
    from spectramr.infrastructure.orchestration import campaign_inference as ci

    _reverse_campaign(tmp_path)
    monkeypatch.setattr(ci, "submit_inference", lambda *a, **k: pytest.fail("submitted"))
    rc = campaign_infer(
        _args(tmp_path, reverse_mode="single_call_dc", reverse_observed_input="measurement")
    )
    assert rc == 1
    assert "a: SKIP reverse_single_call_dc_measurement: " in capsys.readouterr().out


def test_submit_freezes_the_reverse_override_and_keys_its_record(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from spectramr.infrastructure.orchestration import campaign_inference as ci

    _reverse_campaign(tmp_path)
    seen = {}
    monkeypatch.setattr(ci, "write_snapshot", lambda *a, **k: tmp_path / "a.yaml")
    monkeypatch.setattr(
        ci,
        "_campaign_config",
        lambda *a: SimpleNamespace(
            slurm_defaults=SimpleNamespace(model_dump=lambda: {}), array_concurrency=1
        ),
    )
    monkeypatch.setattr(
        ci.SLURMBackend,
        "generate_array_job_script",
        staticmethod(lambda **kw: seen.update(kw) or "#!/bin/bash\n"),
    )
    monkeypatch.setattr(ci.SLURMBackend, "submit_job", lambda self, script: 123)
    reverse: dict[str, Any] = {"reverse_mode": "replace_freeze_dc_t0", "reverse_observed_input": "measurement"}
    plans = ci.plan_inference(tmp_path, tmp_path, **reverse)
    assert ci.submit_inference(plans, tmp_path, tmp_path, **reverse) == 123
    assert seen["overrides_file_text"] == (
        f"{REVERSE_MODE_OVERRIDE}\n{REVERSE_OBS_OVERRIDE}\n{SKIP_VALIDATION}\n"
    )
    # Two modes' arrays may run at once; their per-task audit/yield/snapshot files must not meet.
    assert seen["dispatch_dir"] == str(tmp_path / f"dispatch_inference_{KEYED}")
    assert not (tmp_path / ci.STATE).exists()
    state = json.loads((tmp_path / f"inference_state_{KEYED}.json").read_text())
    assert (state["reverse_sampling_mode"], state["reverse_observed_input"]) == (
        "replace_freeze_dc_t0",
        "measurement",
    )


def test_the_task_routes_into_the_keyed_dir_and_hands_the_override_to_train(tmp_path, capsys):
    run = tmp_path / "camp" / "arm"
    (run / "checkpoints").mkdir(parents=True)
    (run / "resolved_config.json").write_text(json.dumps({"_declared": {"training": {}}}))
    (tmp_path / "o.txt").write_text(f"{REVERSE_MODE_OVERRIDE}\n{REVERSE_OBS_OVERRIDE}\n")
    cfg = tmp_path / "arm.yaml"
    cfg.write_text("training:\n  max_iterations: 10\nparallel:\n  strategy: none\n")
    (tmp_path / "m.txt").write_text(f"{cfg}\n")
    (tmp_path / "c.txt").write_text(f"{run / 'checkpoints' / 'best.safetensors'}\n")
    rc = md.main(
        [
            "--manifest", str(tmp_path / "m.txt"), "--index", "0", "--output-base", "/camp",
            "--inference-checkpoints", str(tmp_path / "c.txt"),
            "--overrides-file", str(tmp_path / "o.txt"), "--dry-run", "--no-audit",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert f"training.output_dir=/camp/arm/inference/{KEYED}" in out
    assert f"--override {REVERSE_MODE_OVERRIDE}" in out and f"--override {REVERSE_OBS_OVERRIDE}" in out


def test_export_does_not_advertise_the_reverse_flags():
    """Export traces one forward call, which runs no reverse loop: the flag would be unread."""
    from spectramr.cli.app import build_parser

    with pytest.raises(SystemExit):
        build_parser().parse_args(
            ["export", "--model", "/x/best.pt", "--config", "/x/arm.yaml", "--reverse-mode", "additive"]
        )


def test_a_plain_check_ignores_an_arm_graded_only_under_a_mode(tmp_path):
    from spectramr.cli.campaign_infer import campaign_infer

    _reverse_campaign(tmp_path)
    (tmp_path / "a" / "final_eval.json").write_text("{}")
    _done(tmp_path / "a" / "inference" / KEYED)
    campaign_infer(_args(tmp_path, check=True))
    assert not (tmp_path / "a" / "inference" / "parity.json").exists()


def test_without_the_flags_the_stamps_carry_no_reverse_keys(tmp_path, monkeypatch):
    """A default pass's inference_source.json and inference_state.json are unchanged."""
    from types import SimpleNamespace

    from spectramr.cli.inference_dispatch import SOURCE_JSON, write_source
    from spectramr.infrastructure.orchestration import campaign_inference as ci

    write_source(tmp_path / "inference", checkpoint="c", config="a.yaml", settings="r.json")
    stamp = json.loads((tmp_path / "inference" / SOURCE_JSON).read_text())
    assert not {"reverse_sampling_mode", "reverse_observed_input"} & set(stamp)
    camp = tmp_path / "camp"
    camp.mkdir()
    _reverse_campaign(camp)
    seen = {}
    monkeypatch.setattr(ci, "write_snapshot", lambda *a, **k: camp / "a.yaml")
    monkeypatch.setattr(
        ci,
        "_campaign_config",
        lambda *a: SimpleNamespace(
            slurm_defaults=SimpleNamespace(model_dump=lambda: {}), array_concurrency=1
        ),
    )
    monkeypatch.setattr(
        ci.SLURMBackend,
        "generate_array_job_script",
        staticmethod(lambda **kw: seen.update(kw) or "#!/bin/bash\n"),
    )
    monkeypatch.setattr(ci.SLURMBackend, "submit_job", lambda self, script: 1)
    ci.submit_inference(ci.plan_inference(camp, camp), camp, camp)
    state = json.loads((camp / ci.STATE).read_text())
    assert not {"reverse_sampling_mode", "reverse_observed_input"} & set(state)
    assert seen["dispatch_dir"] == str(camp / "dispatch_inference")


def test_the_source_stamp_records_both_flags(tmp_path):
    from spectramr.cli.inference_dispatch import SOURCE_JSON, write_source

    out = tmp_path / "inference" / KEYED
    write_source(
        out,
        checkpoint="c",
        config="a.yaml",
        settings="r.json",
        reverse_mode="replace_freeze_dc_t0",
        reverse_observed_input="measurement",
    )
    stamp = json.loads((out / SOURCE_JSON).read_text())
    assert (stamp["reverse_sampling_mode"], stamp["reverse_observed_input"]) == (
        "replace_freeze_dc_t0",
        "measurement",
    )


# -- -O / --override: grade under an extended setting, into its own keyed pass ------------------

SCORING = 'validation.scoring.compute=["psnr","ssim","lpips"]'


@pytest.mark.parametrize(
    "verb", [["campaign", "infer", "/c"], ["infer", "--checkpoint", "/x/best.pt", "--test-split"]]
)
def test_the_inference_verbs_take_a_repeatable_override(verb):
    from spectramr.cli.app import build_parser

    args = build_parser().parse_args([*verb, "-O", SCORING, "--override", "data.loader.batch_size=1"])
    assert args.override == [SCORING, "data.loader.batch_size=1"]


@pytest.mark.parametrize(
    ("raw", "why"),
    [
        (["validation.scoring.compute=[psnr]"], "must be JSON"),
        (["nokey"], "expected one KEY=VALUE"),
        ([REVERSE_MODE_OVERRIDE], "use --reverse-mode"),
        (["model.model_kwargs.kspace_pe_gap_rule=column"], "use --pe-gap-rule"),
        (["training.output_dir=/elsewhere"], "routes its own output"),
        (["data.loader.batch_size=1", "data.loader.batch_size=2"], "given twice"),
        (['model.model_kwargs={"reverse_sampling_mode":"additive"}'], "contains model.model_kwargs"),
        (['training={"max_iterations":3}'], "contains training.output_dir"),
        (['model={"model_kwargs":{}}'], "which -O may not set"),
    ],
)
def test_a_bad_override_is_refused_before_anything_is_planned(raw, why):
    from spectramr.cli.inference_dispatch import normalize_inference_overrides

    with pytest.raises(ValueError, match=why):
        normalize_inference_overrides(raw)


def test_overrides_are_normalised_to_the_frozen_spelling():
    from spectramr.cli.inference_dispatch import normalize_inference_overrides

    assert normalize_inference_overrides([" validation.scoring.compute = [\"psnr\"] "]) == [
        'validation.scoring.compute=["psnr"]'
    ]


def test_the_flag_owned_keys_are_the_inference_flags_knobs():
    from spectramr.core import run_artifacts as ra
    from spectramr.models.generators.kspace_geometry_stamp import PE_GAP_RULE_KNOB
    from spectramr.models.generators.kspace_horizon_stamp import LEGACY_TIMESTEPS_KNOB

    assert f"model.model_kwargs.{LEGACY_TIMESTEPS_KNOB}" == ra.LEGACY_TIMESTEPS_OVERRIDE_KEY
    assert f"model.model_kwargs.{PE_GAP_RULE_KNOB}" == ra.PE_GAP_RULE_OVERRIDE_KEY


def test_overrides_are_refused_with_check(tmp_path):
    from spectramr.cli.campaign_infer import campaign_infer

    _reverse_campaign(tmp_path)
    assert campaign_infer(_args(tmp_path, check=True, override=[SCORING])) == 1


@pytest.mark.parametrize(
    ("existing", "overrides"),
    [
        ("inference", [SCORING]),
        ("inference/override_{key}", []),
        ("inference/override_{key}", ['validation.scoring.compute=["psnr"]']),
    ],
    ids=["default_vs_set", "set_vs_default", "set_vs_other_set"],
)
def test_one_override_set_s_result_does_not_mark_another_done(tmp_path, existing, overrides):
    from spectramr.core.run_artifacts import override_key
    from spectramr.infrastructure.orchestration import campaign_inference as ci

    _reverse_campaign(tmp_path)
    _done(tmp_path / "a" / existing.format(key=override_key([SCORING])))
    (plan,) = ci.plan_inference(tmp_path, tmp_path, overrides=overrides)
    assert plan.skip_reason is None and not plan.already_done


def test_an_override_set_s_own_result_marks_it_done(tmp_path):
    from spectramr.core.run_artifacts import override_key
    from spectramr.infrastructure.orchestration import campaign_inference as ci

    _reverse_campaign(tmp_path)
    _done(tmp_path / "a" / "inference" / f"override_{override_key([SCORING])}")
    (plan,) = ci.plan_inference(tmp_path, tmp_path, overrides=[SCORING])
    assert plan.already_done


def test_an_override_the_frozen_settings_reject_fails_the_arm_by_name(tmp_path):
    from spectramr.infrastructure.orchestration import campaign_inference as ci

    _reverse_campaign(tmp_path)
    (plan,) = ci.plan_inference(tmp_path, tmp_path, overrides=["validation.scoring.compute=7"])
    assert plan.skip_reason.startswith("override_") and "-O: " in plan.skip_reason


def test_submit_freezes_the_overrides_and_keys_dispatch_and_record(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from spectramr.core.run_artifacts import override_key
    from spectramr.infrastructure.orchestration import campaign_inference as ci

    _reverse_campaign(tmp_path)
    seen = {}
    monkeypatch.setattr(ci, "write_snapshot", lambda *a, **k: tmp_path / "a.yaml")
    monkeypatch.setattr(
        ci,
        "_campaign_config",
        lambda *a: SimpleNamespace(
            slurm_defaults=SimpleNamespace(model_dump=lambda: {}), array_concurrency=1
        ),
    )
    monkeypatch.setattr(
        ci.SLURMBackend,
        "generate_array_job_script",
        staticmethod(lambda **kw: seen.update(kw) or "#!/bin/bash\n"),
    )
    monkeypatch.setattr(ci.SLURMBackend, "submit_job", lambda self, script: 7)
    reverse: dict[str, Any] = {"reverse_mode": "replace_freeze_dc_t0", "reverse_observed_input": "measurement"}
    plans = ci.plan_inference(tmp_path, tmp_path, overrides=[SCORING], **reverse)
    assert ci.submit_inference(plans, tmp_path, tmp_path, overrides=[SCORING], **reverse) == 7
    assert seen["overrides_file_text"] == (
        f"{REVERSE_MODE_OVERRIDE}\n{REVERSE_OBS_OVERRIDE}\n{SCORING}\n{SKIP_VALIDATION}\n"
    )
    sub = f"{KEYED}_override_{override_key([SCORING])}"
    assert seen["dispatch_dir"] == str(tmp_path / f"dispatch_inference_{sub}")
    state = json.loads((tmp_path / f"inference_state_{sub}.json").read_text())
    assert state["overrides"] == [SCORING]


def test_the_task_keys_its_dir_and_hands_the_overrides_to_train(tmp_path, capsys):
    from spectramr.core.run_artifacts import override_key

    run = tmp_path / "camp" / "arm"
    (run / "checkpoints").mkdir(parents=True)
    (run / "resolved_config.json").write_text(json.dumps({"_declared": {"training": {}}}))
    (tmp_path / "o.txt").write_text(f"{REVERSE_MODE_OVERRIDE}\n{SCORING}\n")
    cfg = tmp_path / "arm.yaml"
    cfg.write_text("training:\n  max_iterations: 10\nparallel:\n  strategy: none\n")
    (tmp_path / "m.txt").write_text(f"{cfg}\n")
    (tmp_path / "c.txt").write_text(f"{run / 'checkpoints' / 'best.safetensors'}\n")
    argv = [
        "--manifest", str(tmp_path / "m.txt"), "--index", "0", "--output-base", str(tmp_path / "camp"),
        "--inference-checkpoints", str(tmp_path / "c.txt"),
        "--overrides-file", str(tmp_path / "o.txt"), "--no-audit",
    ]
    assert md.main([*argv, "--dry-run"]) == 0
    sub = f"reverse_replace_freeze_dc_t0_override_{override_key([SCORING])}"
    out = capsys.readouterr().out
    assert f"training.output_dir={run / 'inference' / sub}" in out
    assert f"--override {SCORING}" in out


def test_a_plain_check_ignores_an_arm_graded_only_under_an_override_set(tmp_path):
    from spectramr.cli.campaign_infer import campaign_infer

    _reverse_campaign(tmp_path)
    (tmp_path / "a" / "final_eval.json").write_text("{}")
    _done(tmp_path / "a" / "inference" / "override_0123456789")
    campaign_infer(_args(tmp_path, check=True))
    assert not (tmp_path / "a" / "inference" / "parity.json").exists()


def test_overrides_that_set_the_same_values_key_the_same_pass():
    from spectramr.core.run_artifacts import override_key

    assert override_key(['a.b=["psnr","ssim"]', "c.d=yes", "e.f=1e-4"]) == override_key(
        ['a.b=[ "psnr", "ssim" ]', "c.d=true", "e.f=0.0001"]
    )
    assert override_key(['a.b=["psnr"]']) != override_key(['a.b=["ssim"]'])


# --- campaign infer --calibrate-residual (Stage A, A3) ----------------------------


def test_the_calibrate_flag_is_parsed():
    from spectramr.cli.app import build_parser

    assert build_parser().parse_args(["campaign", "infer", "/c", "--calibrate-residual"]).calibrate_residual
    assert not build_parser().parse_args(["campaign", "infer", "/c"]).calibrate_residual


def _calibration_submit(
    tmp_path, monkeypatch, *, arms=(("a", True),), artifact=None, params=None, refuse=None, **kw
):
    """Run ``campaign infer --calibrate-residual``; returns (exit code, submit kwargs or None).

    ``artifact`` is ``"valid"`` or the text of a damaged artifact beside arm a's checkpoint;
    ``params`` the campaign's SLURM defaults; ``refuse`` a message the plan-time
    ``calibration_pass_settings`` raises (a leak, an uncalibratable contrast).
    """
    from types import SimpleNamespace

    import spectramr.config.overrides as overrides_mod
    from spectramr.cli.campaign_infer import campaign_infer
    from spectramr.infrastructure.calibration import residual_calibration as rc
    from spectramr.infrastructure.orchestration import campaign_inference as ci
    from spectramr.infrastructure.validation import resolved_config_rebuild as rca

    _campaign(tmp_path, list(arms))
    if artifact == "valid":
        from tests.unit.infrastructure.training.strategies import _residual_fixtures as fx

        fx.artifact(tmp_path / "a", fx.config(), name="best.safetensors")
    elif artifact is not None:
        rc.calibration_path(tmp_path / "a" / "checkpoints" / "best.safetensors").write_text(
            artifact
        )
    defaults = {"gpus": 1, "nodes": 1, "ntasks": 1, **(params or {})}
    monkeypatch.setattr(ci, "campaign_slurm_params", lambda c, b, o: {**defaults, **(o or {})})
    monkeypatch.setattr(rca, "regrade_settings", lambda c: (SimpleNamespace(), None))
    monkeypatch.setattr(overrides_mod, "apply_overrides", lambda s, lines: s)

    def _settings(s):
        if refuse is not None:
            raise ValueError(refuse)
        return s

    monkeypatch.setattr(rc, "calibration_pass_settings", _settings)
    submitted = []
    monkeypatch.setattr(ci, "submit_inference", lambda plans, *a, **k: submitted.append((plans, k)))
    code = campaign_infer(_args(tmp_path, calibrate_residual=True, **kw))
    return code, (submitted[0] if submitted else None)


def test_calibrate_submits_the_array_with_the_calibrate_override(tmp_path, monkeypatch):
    """A GPU pass (9b): submitted like any re-grade, never run here; --slurm/--time are read."""
    from spectramr.cli.inference_dispatch import CALIBRATE_RESIDUAL_OVERRIDE
    from spectramr.infrastructure.orchestration import campaign_inference as ci

    monkeypatch.setattr(ci, "_override_defect", lambda ckpt, overrides: None)
    code, (plans, kwargs) = _calibration_submit(
        tmp_path, monkeypatch, dry_run=False, slurm=["mem=8G"], time="2:00:00", concurrency=2
    )
    assert code == 0
    assert kwargs["overrides"] == [CALIBRATE_RESIDUAL_OVERRIDE]
    assert kwargs["slurm_overrides"] == {"mem": "8G", "time": "2:00:00"}
    assert kwargs["concurrency"] == 2
    assert [p.name for p in plans if p.skip_reason is None] == ["a"]


def test_calibrate_skips_an_arm_already_calibrated_unless_forced(tmp_path, monkeypatch):
    from spectramr.infrastructure.orchestration import campaign_inference as ci

    monkeypatch.setattr(ci, "_override_defect", lambda ckpt, overrides: None)
    code, submitted = _calibration_submit(tmp_path, monkeypatch, artifact="valid", dry_run=False)
    assert submitted is None and code == 0
    forced = tmp_path / "forced"
    forced.mkdir()
    code, (plans, _) = _calibration_submit(
        forced, monkeypatch, artifact="valid", dry_run=False, force=True
    )
    assert code == 0 and plans[0].skip_reason is None


@pytest.mark.parametrize("damaged", ['{"version": 4, "key": {', "{}", "[]"])
def test_a_truncated_or_invalid_artifact_is_refit_not_skipped(
    tmp_path, monkeypatch, capsys, damaged
):
    """PLANTED: an `.is_file()` check would count a half-written artifact as done."""
    from spectramr.infrastructure.orchestration import campaign_inference as ci

    monkeypatch.setattr(ci, "_override_defect", lambda ckpt, overrides: None)
    code, (plans, _) = _calibration_submit(tmp_path, monkeypatch, artifact=damaged, dry_run=False)
    assert code == 0 and plans[0].skip_reason is None
    assert "unreadable, refitting" in capsys.readouterr().out


@pytest.mark.parametrize("params", [{"gpus": 2}, {"nodes": 2}, {"ntasks": 4}])
def test_a_multi_process_allocation_is_refused_at_plan_time(tmp_path, monkeypatch, capsys, params):
    """PLANTED: torchrun ranks would each fit a shard and race to write one artifact."""
    from spectramr.infrastructure.orchestration import campaign_inference as ci

    monkeypatch.setattr(ci, "_override_defect", lambda ckpt, overrides: None)
    code, submitted = _calibration_submit(tmp_path, monkeypatch, params=params, dry_run=False)
    assert code == 1 and submitted is None
    assert "single-GPU, single-process" in capsys.readouterr().out


def test_a_leaky_manifest_is_refused_on_the_login_node(tmp_path, monkeypatch, capsys):
    """PLANTED: the leakage scan runs at plan time, not inside an allocated GPU task."""
    from spectramr.infrastructure.orchestration import campaign_inference as ci

    monkeypatch.setattr(ci, "_override_defect", lambda ckpt, overrides: None)
    code, submitted = _calibration_submit(
        tmp_path, monkeypatch, refuse="calibration manifest leaks (subject-level)", dry_run=False
    )
    assert code == 1 and submitted is None
    assert "calibration manifest leaks" in capsys.readouterr().out


def test_calibrate_refuses_an_arm_its_frozen_settings_cannot_calibrate(tmp_path, monkeypatch):
    """The override is applied to each arm's frozen settings at plan time, before submission."""
    code, submitted = _calibration_submit(tmp_path, monkeypatch, dry_run=False)
    assert code == 1 and submitted is None


@pytest.mark.parametrize(
    "extra",
    [
        {"check": True},
        {"reverse_mode": "single_call_dc"},
        {"legacy_checkpoint_timesteps": 8},
        {"pe_gap_rule": "column"},
    ],
)
def test_calibrate_refuses_a_flag_it_would_not_read(tmp_path, caplog, extra):
    from spectramr.cli.campaign_infer import campaign_infer

    _campaign(tmp_path, [("a", True)])
    with caplog.at_level("ERROR"):
        args = _args(tmp_path, calibrate_residual=True, **{"dry_run": False, **extra})
        assert campaign_infer(args) == 1
    assert "does not read" in caplog.text


@pytest.mark.parametrize("asked", [False, True])
def test_the_array_is_told_whether_validation_was_asked_for(tmp_path, monkeypatch, asked):
    from spectramr.cli.campaign_infer import campaign_infer
    from spectramr.infrastructure.orchestration import campaign_inference as ci

    _ladder_campaign(tmp_path, {"a": 29})
    seen = {}
    monkeypatch.setattr(ci, "submit_inference", lambda *a, **kw: seen.update(kw))
    assert campaign_infer(_args(tmp_path, with_validation=asked)) == 0
    assert seen["with_validation"] is asked


def test_only_a_plain_regrade_skips_validation():
    """A calibration is fitted on the pass; ``false`` is spelled out over a config that sets it."""
    from spectramr.core.run_artifacts import (
        CALIBRATE_RESIDUAL_OVERRIDE,
        validation_pass_override,
    )

    assert validation_pass_override(False, ["a.b=1"]) == SKIP_VALIDATION
    kept = "training.test_pass_only=false"
    assert validation_pass_override(True, []) == kept
    assert validation_pass_override(False, [CALIBRATE_RESIDUAL_OVERRIDE]) == kept


def test_with_validation_is_refused_with_check(tmp_path):
    from spectramr.cli.campaign_infer import campaign_infer

    _ladder_campaign(tmp_path, {"a": 29})
    assert campaign_infer(_args(tmp_path, check=True, with_validation=True)) == 1


def test_the_skip_line_does_not_key_the_output_directory():
    from spectramr.core.run_artifacts import user_overrides_from_lines

    assert user_overrides_from_lines([SKIP_VALIDATION, "a.b=1"]) == ["a.b=1"]
