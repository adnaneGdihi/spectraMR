"""Every entry point seeds from ``run.seed``, not the retired ``training.seed``.

``main.py`` computed ``getattr(settings.training, "seed", None) or 42`` in four
places. Phase 4b moved the key to ``run:`` and made ``training.seed`` a
**raise**-posture rename, so the attribute is absent from
``TrainingStrategyConfigSchema`` *and* rejected in YAML -- the ``getattr`` could
never succeed and every path silently used 42.

``pipelines/train.py`` reads ``config.run.seed`` directly, so training was
unaffected. ``predict`` routes through the inference
pipeline and never reaches that reader, so it seeded at 42 regardless of what
the arm declared, and the report bundle stamped ``seed: None`` into provenance.
"""

from __future__ import annotations

import inspect

import pytest

from spectramr.config.schemas.renames import RENAMES
from spectramr.config.schemas.training.base import TrainingStrategyConfigSchema
from spectramr.config.settings import TrainingSettings


def _settings(seed: int) -> TrainingSettings:
    return TrainingSettings.settings_from_dict(
        {
            "data": {"train_path": "/tmp/t", "val_path": "/tmp/v"},
            "optimization": {"optimizer": {"learning_rate": 1e-4}},
            "logging": {},
            "model": {"model_type": "unet"},
            "run": {"seed": seed},
        }
    )


@pytest.mark.unit
def test_training_seed_is_a_raise_rename_with_no_attribute_left():
    assert RENAMES["training.seed"].canonical == "run.seed"
    assert RENAMES["training.seed"].posture == "raise"
    assert "seed" not in TrainingStrategyConfigSchema.model_fields


@pytest.mark.unit
def test_run_seed_resolves_and_is_not_the_default():
    settings = _settings(1234)
    assert settings.run.seed == 1234
    # The tell for the old defect: a declared seed that silently became 42.
    assert settings.run.seed != 42


@pytest.mark.unit
def test_no_entry_point_still_reads_the_retired_spelling():
    """Grep the modules that were repointed.

    A negative source assertion is normally weak, but here the retired spelling
    cannot appear in a fixed file even as documentation: every one of these
    modules names the NEW path in its comment, so a match is a real reader.
    """
    from spectramr import main
    from spectramr.pipelines import training as train
    from spectramr.pipelines.training.pipeline import seeding

    for mod in (main, train, seeding):
        src = inspect.getsource(mod)
        assert 'getattr(settings.training, "seed"' not in src
        assert 'getattr(config, "seed"' not in src

    assert "run.seed" in inspect.getsource(main)
    assert "SeedPlan.from_settings(config" in inspect.getsource(seeding)


def _train_with_cli_seed(monkeypatch, cli_seed, declared=1234):
    import argparse

    import spectramr.main as main_mod
    from spectramr.core.execution_ledger import ExecutionLedger

    settings = _settings(declared)
    seen: dict = {}
    monkeypatch.setattr(
        main_mod.TrainingSettings, "from_yaml", classmethod(lambda _cls, _p: settings)
    )
    monkeypatch.setattr(ExecutionLedger, "begin_run", classmethod(lambda _cls, **_k: None))
    monkeypatch.setattr(
        main_mod, "initialize_accelerator", lambda _device, plan, **_k: seen.update(accel=plan.master)
    )

    def _pipeline(cfg, **_k):
        seen["pipeline"] = cfg.run.seed
        return {"success": True}

    monkeypatch.setattr("spectramr.pipelines.run_training_pipeline", _pipeline)
    args = argparse.Namespace(
        config="unused.yaml", seed=cli_seed, device="cpu", override=None, dry_run=False, resume=None
    )
    getattr(main_mod, "__common_train_setup")(args)
    return seen


@pytest.mark.unit
@pytest.mark.parametrize("cli_seed", [0, 7])
def test_cli_seed_reaches_run_seed_the_accelerator_and_the_pipeline(monkeypatch, cli_seed):
    seen = _train_with_cli_seed(monkeypatch, cli_seed)
    assert seen == {"accel": cli_seed, "pipeline": cli_seed}


@pytest.mark.unit
def test_without_cli_seed_the_declared_run_seed_stands(monkeypatch):
    assert _train_with_cli_seed(monkeypatch, None) == {"accel": 1234, "pipeline": 1234}
