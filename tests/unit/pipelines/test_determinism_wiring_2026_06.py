"""``run_training_pipeline`` must honour ``config.training.deterministic``.

Part of the 2026-06 determinism-SSOT unification: the pipeline previously
hardcoded ``set_global_seed(seed, deterministic=True)``, making the schema
knob a silent no-op (pitfall #15) on the seed-controller mechanism. The knob
is resolved by ``SeedPlan.from_settings``, the one owner every entry point shares.
"""

from __future__ import annotations

import pytest

import spectramr.pipelines.training as train_mod
from spectramr.pipelines.training.pipeline import seeding
from spectramr.config.settings import TrainingSettings
from spectramr.core.seeding import Determinism, SeedPlan

pytestmark = pytest.mark.unit


def resolved_determinism(settings) -> Determinism:
    return SeedPlan.from_settings(settings).determinism


def _settings(**training) -> TrainingSettings:
    return TrainingSettings(
        model={}, data={}, optimization={}, logging={},
        training={"training_mode": "reconstruction", **training},
    )


@pytest.mark.parametrize("declared", ["off", "warn", "strict"])
def test_reads_the_declared_mode(declared) -> None:
    assert resolved_determinism(_settings(deterministic=declared)) is Determinism(declared)


def test_absent_knob_defaults_off() -> None:
    assert resolved_determinism(_settings()) is Determinism.OFF


def test_the_pipeline_reads_the_one_owner() -> None:
    # By owner, not identity: other tests reload ``spectramr.accelerator``.
    assert seeding.seed_libraries.__module__ == "spectramr.core.seed_libraries"
    assert not hasattr(train_mod, "_determinism_from_config")


class _StopError(Exception):
    pass


@pytest.mark.parametrize("declared", ["off", "warn"])
def test_yaml_value_reaches_stage_zero_seeding(monkeypatch, tmp_path, declared) -> None:
    import yaml

    cfg = tmp_path / "arm.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "config_version": "1.0",
                "model": {}, "data": {}, "optimization": {}, "logging": {},
                "training": {"training_mode": "reconstruction", "deterministic": declared},
            }
        )
    )
    settings = TrainingSettings.from_yaml(cfg)
    seen = {}

    def _seed(plan, phase, **_policy):
        seen["deterministic"] = plan.determinism
        raise _StopError

    monkeypatch.setattr(seeding, "seed_libraries", _seed)
    with pytest.raises(_StopError):
        train_mod.run_training_pipeline(settings)
    assert seen["deterministic"] is Determinism(declared)


@pytest.mark.parametrize(
    ("declared", "expected"),
    [({}, (False, "highest")), ({"allow_tf32": True, "float32_matmul_precision": "high"}, (True, "high"))],
)
def test_fp32_policy_reaches_stage_zero_seeding(monkeypatch, declared, expected) -> None:
    """``optimization.precision``'s TF32 policy reaches the pipeline's own seeding."""
    settings = TrainingSettings(
        model={}, data={}, logging={}, optimization={"precision": declared},
        training={"training_mode": "reconstruction"},
    )
    seen = {}

    def _seed(plan, phase, **policy):
        seen.update(policy)
        raise _StopError

    monkeypatch.setattr(seeding, "seed_libraries", _seed)
    with pytest.raises(_StopError):
        train_mod.run_training_pipeline(settings)
    assert (seen["allow_tf32"], seen["float32_matmul_precision"]) == expected
    assert seen["precision_source"] == "optimization.precision"
