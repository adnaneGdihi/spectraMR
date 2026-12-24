"""Regression test for BB8.

``infer_command`` previously called ``run_inference_pipeline`` with
three kwargs the function never accepted (``model_path``,
``override_config``, ``override_model_type``). Every ``infer``
invocation crashed with ``TypeError``. The post-fix code passes only
the kwargs from the canonical signature in ``src/pipelines/infer.py``.
"""

from __future__ import annotations

import inspect

import pytest

from spectramr.config.schemas.seeds import RunSeedsSchema
from spectramr.pipelines.infer import run_inference_pipeline
from tests.unit.test_accelerator import restore_cudnn_flags  # noqa: F401  (fixture)
from tests.utils.repo_scripts import require_repo_file


def test_infer_command_only_uses_supported_kwargs() -> None:
    """Pin the signature contract so future drift fails this test."""
    sig_params = set(inspect.signature(run_inference_pipeline).parameters)
    expected = {
        "config_path",
        "checkpoint_path",
        "input_path",
        "output_path",
        "device",
        "batch_size",
    }
    assert expected <= sig_params, (
        f"run_inference_pipeline lost one of the expected kwargs: "
        f"{expected - sig_params}. infer_command depends on these."
    )

    # The legacy bad kwargs must NOT silently re-appear as accepted
    # parameter names (which would mask the regression).
    banned = {"model_path", "override_config", "override_model_type"}
    leaked = banned & sig_params
    assert not leaked, (
        f"run_inference_pipeline gained legacy kwarg(s) {leaked}. "
        "If a real config-override path is needed, surface it explicitly "
        "via TrainingSettings.from_yaml at the call site, not through a "
        "second parallel kwarg."
    )


def test_main_infer_command_does_not_pass_banned_kwargs() -> None:
    """Source-level guard against the bad call site re-appearing."""
    from pathlib import Path

    # Derive the source path from the imported module — the old hardcoded
    # ``src/main.py`` went stale in the src→spectramr refactor and the guard
    # silently failed on FileNotFoundError ever since.
    import spectramr.main as main_mod

    main_src = Path(main_mod.__file__).read_text()
    # Find the body of infer_command — between its `def` and the next
    # `def ` at column 0. Crude but enough to scope the check.
    start = main_src.index("def infer_command(args:")
    end = main_src.index("\ndef ", start + 1)
    body = main_src[start:end]

    for bad in ("model_path=", "override_config=", "override_model_type="):
        assert bad not in body, (
            f"infer_command re-introduced kwarg `{bad}` — "
            "run_inference_pipeline doesn't accept it (TypeError at runtime). "
            "See TODO/audit/00_implementation_tracker.md BB8."
        )


# ── Determinism knob wiring (2026-06 determinism SSOT) ─────────────────


def test_infer_command_resolves_seed_and_determinism_from_config(
    monkeypatch, tmp_path
) -> None:
    """Pitfall-#15 regression (2026-07-01): ``infer`` hardcoded
    ``initialize_accelerator(args.device, 42)``, silently ignoring
    ``run.seed`` and ``training.deterministic`` from the required
    ``--config`` YAML. Both are now resolved from the config.

    2026-07-14 (issue #285): ``fake_init`` was a **stale double** — it lacked the
    ``pipeline`` kwarg ``main.py`` now forwards, so every run of this test died
    with ``TypeError`` instead of checking anything. It has been red on ``dev``
    ever since, invisible because Actions is disabled on this repo. The fake now
    mirrors the real keyword-only signature, and ``pipeline`` is asserted rather
    than merely absorbed: it defaults to ``"train"`` in
    ``accelerator.initialize_accelerator``, so an ``infer`` call that stopped
    passing it would be graded against the wrong pipeline class by the
    accelerated-run contract (``HEAVY_PIPELINES``) — silently, and this test is
    the only thing watching.
    """
    import argparse

    import yaml

    import spectramr.main as main_mod

    with open(require_repo_file("experiments/inprogress/dummy/dummy_gan.yaml"), encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    raw.setdefault("training", {})["deterministic"] = "off"
    raw["training"]["enable_cudnn"] = False
    # `seed` is a fact about the RUN. Both `training.seed` and the top-level `seed` were
    # retired to `run.seed` on 2026-07-31 with posture=raise, so a fixture declaring
    # either fails to construct.
    raw.setdefault("run", {})["seed"] = 777
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump(raw), encoding="utf-8")

    captured = {}

    def fake_init(
        device,
        plan=None,
        *,
        pipeline="train",
        enable_cudnn=True,
        **_policy,
    ):
        captured["init"] = (device, plan.master, plan.determinism)
        captured["pipeline"] = pipeline
        captured["enable_cudnn"] = enable_cudnn

    monkeypatch.setattr(main_mod, "initialize_accelerator", fake_init)
    monkeypatch.setattr(
        "spectramr.pipelines.run_inference_pipeline",
        lambda **kw: {"success": True},
    )
    args = argparse.Namespace(
        config=cfg,
        checkpoint=tmp_path / "ckpt.pt",
        input=tmp_path / "in",
        output=tmp_path / "out",
        device="cpu",
    )
    main_mod.infer_command(args)

    assert captured["init"] == ("cpu", 777, "off"), (
        "infer_command must resolve seed/determinism from --config, "
        "not hardcode (42, deterministic=True)"
    )
    assert captured["enable_cudnn"] is False, "training.enable_cudnn never reached infer"
    assert captured["pipeline"] == "infer", (
        "infer_command must tag the accelerator init with pipeline='infer'; it "
        "defaults to 'train', so dropping it would silently grade the inference "
        "path against the wrong HEAVY_PIPELINES entry (accelerated-run contract)."
    )


def test_main_no_longer_hardcodes_cudnn_override() -> None:
    """The '[AUDIT FIX] Enforce Full Determinism' blocks must be gone.

    They overrode the cudnn policy AFTER ``initialize_accelerator`` on every
    command, making ``config.training.deterministic`` unreadable-by-design.
    The policy now lives in ``SeedPlan.determinism``.
    """
    import inspect

    import spectramr.main as main_mod

    src = inspect.getsource(main_mod)
    assert "cudnn.benchmark = False" not in src
    assert "cudnn.deterministic = True" not in src


@pytest.mark.usefixtures("restore_cudnn_flags")
@pytest.mark.parametrize("pipeline", ["infer", "predict"])
@pytest.mark.parametrize("declared", [False, None])
def test_inference_preamble_applies_the_declared_cudnn_flag(
    monkeypatch, tmp_path, pipeline, declared
) -> None:
    """``infer``/``predict`` take no ``--override``: the YAML key is the only source."""
    import torch
    import yaml

    from spectramr.main import begin_inference_run

    with open(require_repo_file("experiments/inprogress/dummy/dummy_gan.yaml"), encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if declared is not None:
        raw.setdefault("training", {})["enable_cudnn"] = declared
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump(raw), encoding="utf-8")

    torch.backends.cudnn.enabled = declared is not None
    _settings, device = begin_inference_run(cfg, "cpu", pipeline=pipeline)
    assert str(device) == "cpu"
    assert torch.backends.cudnn.enabled is (declared is None)
    # The default determinism is off, so the autotuner runs wherever cuDNN does.
    assert torch.backends.cudnn.benchmark is (declared is None)


def test_infer_command_forwards_the_legacy_timesteps_assertion(monkeypatch, tmp_path) -> None:
    """``--legacy-checkpoint-timesteps`` reaches the settings resolver and the pipeline's record."""
    import argparse
    import types

    import spectramr.main as main_mod
    from spectramr.infrastructure.validation import inference_settings

    seen: dict = {}
    settings = types.SimpleNamespace(
        data=types.SimpleNamespace(loader=types.SimpleNamespace(worker_affinity="none")),
        logging=None,
        run=types.SimpleNamespace(seed=1, device=None, seeds=RunSeedsSchema()),
        training=None,
        optimization=types.SimpleNamespace(
            precision=types.SimpleNamespace(allow_tf32=False, float32_matmul_precision="highest")
        ),
    )

    def fake_resolve(config_path, checkpoint_path, **kw):
        seen["resolve"] = kw
        return settings, {}

    monkeypatch.setattr(inference_settings, "resolve_inference_settings", fake_resolve)
    monkeypatch.setattr(main_mod, "_apply_log_level", lambda _s: None)
    monkeypatch.setattr(main_mod, "initialize_accelerator", lambda *a, **k: "cpu")
    monkeypatch.setattr(
        "spectramr.pipelines.run_inference_pipeline",
        lambda **kw: seen.update(pipeline=kw) or {"success": True},
    )
    args = argparse.Namespace(
        config=None, checkpoint=tmp_path / "ckpt.pt", input=tmp_path / "in",
        output=tmp_path / "out", device="cpu", legacy_checkpoint_timesteps=29,
        pe_gap_rule="column", reverse_mode="replace_freeze_dc", reverse_observed_input="state",
    )
    main_mod.infer_command(args)
    assert seen["resolve"]["legacy_checkpoint_timesteps"] == 29
    assert seen["pipeline"]["legacy_checkpoint_timesteps"] == 29
    assert seen["resolve"]["pe_gap_rule"] == seen["pipeline"]["pe_gap_rule"] == "column"
    for key, value in (("reverse_mode", "replace_freeze_dc"), ("reverse_observed_input", "state")):
        assert seen["resolve"][key] == seen["pipeline"][key] == value
