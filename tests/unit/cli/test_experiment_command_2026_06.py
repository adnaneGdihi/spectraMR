"""Regression: the ``experiment`` CLI command was dead-on-arrival.

2026-06-11. ``experiment_command`` built an ``ExperimentDirector`` whose
``validate()`` raised unconditionally (it required generator/loss config the CLI
never supplied), so the command exited 1 before reaching ``run_training_pipeline``.
It now drops the director and translates ``--experiment`` / ``--max-epochs`` /
``--checkpoint-interval`` into config overrides on the SSOT settings, then runs
the canonical training pipeline.
"""

from __future__ import annotations

import argparse

import pytest

from spectramr import main as main_mod
from tests.unit.test_accelerator import restore_cudnn_flags  # noqa: F401  (fixture)


def test_experiment_command_applies_knobs_and_runs_pipeline(monkeypatch):
    captured = {}

    def fake_run(settings, device=None, resume_path=None, **kw):
        captured["settings"] = settings
        captured["resume_path"] = resume_path
        return {"success": True}

    # Avoid touching CUDA / determinism global state in the test.
    monkeypatch.setattr(main_mod, "initialize_accelerator", lambda *a, **k: None)
    # ``run_training_pipeline`` is imported lazily INSIDE experiment_command
    # (startup-perf work, 2026-06), so it must be patched at its source
    # module, not on spectramr.main.
    monkeypatch.setattr("spectramr.pipelines.run_training_pipeline", fake_run)

    args = argparse.Namespace(
        config="experiments/inprogress/dummy/dummy_gan.yaml",
        experiment="exp_unit_test",
        max_epochs=7,
        checkpoint_interval=3,
        resume=None,
        device="cpu",
        seed=0,
        override=None,
    )
    main_mod.experiment_command(args)

    s = captured["settings"]
    assert s.training.epochs == 7
    assert s.checkpoint.save_interval == 3
    assert s.training.output_dir == "experiments/results/exp_unit_test"
    assert captured["resume_path"] is None


def test_experiment_command_honours_config_seed_and_determinism(monkeypatch):
    """Pitfall-#15 regression (2026-07-01): the accelerator used to be
    initialized BEFORE the config was loaded — hardcoded seed 42 and
    deterministic=True — so ``run.seed`` / ``training.deterministic``
    were silent no-ops on this *training* path. The init now runs after
    config load + overrides with the config-resolved policy."""
    captured = {}

    def fake_init(
        device, plan, *, pipeline="train", enable_cudnn=True, **_policy
    ):
        captured["init"] = (device, plan.master, plan.determinism)
        captured["enable_cudnn"] = enable_cudnn

    monkeypatch.setattr(main_mod, "initialize_accelerator", fake_init)
    monkeypatch.setattr(
        "spectramr.pipelines.run_training_pipeline",
        lambda settings, device=None, resume_path=None, **kw: {"success": True},
    )
    args = argparse.Namespace(
        config="experiments/inprogress/dummy/dummy_gan.yaml",
        experiment="exp_determinism", max_epochs=1, checkpoint_interval=1,
        resume=None, device="cpu", seed=None,
        # `training.deterministic` was NOT renamed; only the seed moved.
        override=[
            "training.deterministic=strict",
            "run.seed=1234",
            "training.enable_cudnn=false",
        ],
    )
    main_mod.experiment_command(args)

    assert captured["init"] == ("cpu", 1234, "strict"), (
        "experiment_command must resolve seed/determinism from the "
        "post-override config, not hardcode (42, deterministic=True)"
    )
    assert captured["enable_cudnn"] is False, "training.enable_cudnn never reached experiment"


def test_experiment_command_does_not_use_dead_director():
    import inspect

    src = inspect.getsource(main_mod.experiment_command)
    # The dead director must not be constructed/used (a prose mention in a
    # comment is fine — we assert on the constructor call).
    assert "ExperimentDirector(" not in src
    assert ".validate().build()" not in src
    assert "__common_train_setup(args)" in src


def test_experiment_command_propagates_pipeline_failure(monkeypatch):
    monkeypatch.setattr(main_mod, "initialize_accelerator", lambda *a, **k: None)
    monkeypatch.setattr(
        "spectramr.pipelines.run_training_pipeline",
        lambda *a, **k: {"success": False, "error": "boom"},
    )
    args = argparse.Namespace(
        config="experiments/inprogress/dummy/dummy_gan.yaml",
        experiment="exp_fail", max_epochs=1, checkpoint_interval=1,
        resume=None, device="cpu", seed=0, override=None,
    )
    with pytest.raises(SystemExit) as exc:
        main_mod.experiment_command(args)
    assert exc.value.code == 1


@pytest.mark.usefixtures("restore_cudnn_flags")
def test_experiment_cudnn_override_is_live_at_the_pipeline(monkeypatch):
    """The real accelerator runs; the flags are read where the pipeline starts."""
    import torch

    from spectramr.infrastructure.logging.provenance import torch_runtime

    seen = {}

    def fake_run(settings, device=None, resume_path=None, **kw):
        seen["state"] = (torch.backends.cudnn.enabled, torch.backends.cudnn.benchmark)
        seen["provenance"] = torch_runtime()["cudnn_enabled"]
        return {"success": True}

    monkeypatch.setattr("spectramr.pipelines.run_training_pipeline", fake_run)
    torch.backends.cudnn.enabled = True
    args = argparse.Namespace(
        config="experiments/inprogress/dummy/dummy_gan.yaml",
        experiment="exp_cudnn", max_epochs=1, checkpoint_interval=1,
        resume=None, device="cpu", seed=None,
        override=["training.enable_cudnn=false"],
    )
    main_mod.experiment_command(args)
    # off is not spellable as an override (a bare off parses as a boolean), so only cuDNN is overridden.
    assert seen["state"] == (False, False)
    assert seen["provenance"] is False


@pytest.mark.parametrize(
    "override",
    # The dummy arm declares training.device, which outranks run.device.
    [["training.device=cpu"], ["training.device=null", "run.device=cpu"]],
)
def test_experiment_command_honours_the_declared_device(monkeypatch, override):
    """Without --device the config's device reaches the accelerator, as under ``train``."""
    seen = {}
    monkeypatch.setattr(
        main_mod, "initialize_accelerator", lambda device, *a, **k: seen.setdefault("device", device)
    )
    monkeypatch.setattr(
        "spectramr.pipelines.run_training_pipeline", lambda *a, **k: {"success": True}
    )
    args = argparse.Namespace(
        config="experiments/inprogress/dummy/dummy_gan.yaml",
        experiment="exp_device", max_epochs=1, checkpoint_interval=1,
        resume=None, device=None, seed=None, override=override,
    )
    main_mod.experiment_command(args)
    assert seen["device"] == "cpu"
