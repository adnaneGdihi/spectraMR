"""Removed config keys are refused at load, with the reason and the live key (#568 et al.)."""

from __future__ import annotations

import re

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.removals import REMOVALS, RemovalRecord, removals_for_block
from spectramr.config.schemas.renames import RENAMES, reject_renamed_keys


def _minimal(**extra):
    return {
        "logging": {"identity": {"experiment": "t"}},
        "data": {"dataset_type": "kspace"},
        "model": {"model_type": "unet"},
        "optimization": {},
        **extra,
    }


def _declaring(dotted: str, value=True) -> dict:
    """A minimal settings document that declares ``dotted``."""
    doc = _minimal()
    *parents, leaf = dotted.split(".")
    node = doc
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = value
    return doc


@pytest.mark.parametrize("dotted", sorted(REMOVALS))
def test_each_removed_key_is_refused_at_load(dotted: str) -> None:
    """Planted, one per record: the real settings class refuses the key by name."""
    from spectramr.config.settings import TrainingSettings

    value = {"persistent_root": "x"} if dotted == "artifacts" else True
    with pytest.raises(ValidationError, match=re.escape(f"`{dotted}` was ") + "(removed|retired)"):
        TrainingSettings(**_declaring(dotted, value))


@pytest.mark.parametrize(
    ("dotted", "live"),
    [
        ("training.enable_gradient_checkpointing", "optimization.gradient.enable_checkpointing"),
        ("training.num_workers", "data.loader.num_workers"),
        ("physics.coil_sensitivity.estimation_method", "physics.coil_processing.estimation.method"),
        ("artifacts", "training.output_dir"),
        ("early_stopping.check_interval", "validation.schedule.interval_steps"),
        ("model.apply_weight_init", "model.initialization"),
        ("model.weight_init_type", "model.initialization"),
        ("model.weight_init_gain", "model.initialization"),
        ("model.weight_init_activation", "model.initialization"),
        ("physics.digital_twin.transform_seeding", "run.seed"),
    ],
)
def test_the_refusal_names_the_live_key(dotted: str, live: str) -> None:
    assert f"`{live}`" in REMOVALS[dotted].message()


def test_the_twin_snr_range_key_is_refused_by_name() -> None:
    """The VF arms declared ``snr_range``; the twin dropped it, so they ran on the defaults."""
    from spectramr.config.settings import TrainingSettings

    doc = _declaring("physics.digital_twin.snr_range", [15.0, 30.0])
    doc["physics"]["digital_twin"]["enabled"] = True
    with pytest.raises(ValidationError, match=r"`physics\.digital_twin\.snr_range` was removed"):
        TrainingSettings(**doc)


def test_resume_from_refusal_points_a_teacher_path_at_the_distillation_key() -> None:
    msg = REMOVALS["checkpoint.resume_from"].message()
    assert "Move the value to `training.distillation.teacher_checkpoint`" in msg
    assert "would change what the run does" not in msg


def test_the_live_checkpointing_key_still_loads() -> None:
    from spectramr.config.settings import TrainingSettings

    cfg = TrainingSettings(**_minimal(optimization={"gradient": {"enable_checkpointing": True}}))
    assert cfg.optimization.gradient.enable_checkpointing is True


def test_no_removed_key_is_also_a_rename() -> None:
    """A key is either moved or removed; both would give two messages for one fact."""
    assert not set(REMOVALS) & set(RENAMES)


@pytest.mark.parametrize("dotted", sorted(REMOVALS))
def test_no_removed_key_is_still_a_field_of_its_block(dotted: str) -> None:
    """Refused AND declared would be a field nothing can ever set."""
    from spectramr.config.schemas.acceleration import AccelerationConfigSchema
    from spectramr.config.schemas.adapters import AdaptersConfigSchema
    from spectramr.config.schemas.augmentation import AugmentationConfigSchema
    from spectramr.config.schemas.base import DeepSpeedConfigSchema, FSDPConfigSchema
    from spectramr.config.schemas.checkpoint import CheckpointConfigSchema
    from spectramr.config.schemas.data import DataConfigSchema
    from spectramr.config.schemas.early_stopping import EarlyStoppingConfigSchema
    from spectramr.config.schemas.logging import LoggingConfigSchema
    from spectramr.config.schemas.loss import DiffusionLossesConfig
    from spectramr.config.schemas.metrics import MetricsConfigSchema
    from spectramr.config.schemas.model import ModelConfigSchema
    from spectramr.config.schemas.physics import (
        BlochSimulationConfig,
        CoilSensitivityConfig,
        CompressedSensingConfig,
        DataConsistencyConfig,
        DigitalTwinConfig,
        PhysicsConfigSchema,
        RegularizationConfig,
    )
    from spectramr.config.schemas.training.acq_hypernetwork import AcqHypernetworkConfig
    from spectramr.config.schemas.training.base import (
        DiffusionTrainingConfigSchema,
        TrainingStrategyConfigSchema,
    )
    from spectramr.config.schemas.training.bloch_manifold_dps import BlochManifoldDPSConfig
    from spectramr.config.schemas.training.equivariance_conformal import (
        EquivarianceConformalConfig,
    )
    from spectramr.config.schemas.training.operator_id import OperatorIDConfig
    from spectramr.config.schemas.training.phys_residual_conformal import (
        PhysResidualConformalConfig,
    )
    from spectramr.config.schemas.validation import ValidationConfigSchema
    from spectramr.config.settings import TrainingSettings

    owners = {
        **_UNREAD_KNOB_OWNERS(),
        "": [TrainingSettings],
        "validation": [ValidationConfigSchema],
        "checkpoint": [CheckpointConfigSchema],
        "early_stopping": [EarlyStoppingConfigSchema],
        "metrics": [MetricsConfigSchema],
        "logging": [LoggingConfigSchema],
        "model": [ModelConfigSchema],
        "training": [TrainingStrategyConfigSchema],
        "training.acq_hypernetwork": [AcqHypernetworkConfig],
        "training.diffusion": [DiffusionTrainingConfigSchema],
        "losses.diffusion": [DiffusionLossesConfig],
        "training.bloch_manifold_dps": [BlochManifoldDPSConfig],
        "training.equivariance_conformal": [EquivarianceConformalConfig],
        "training.phys_residual_conformal": [PhysResidualConformalConfig],
        "physics": [PhysicsConfigSchema],
        "physics.regularization": [RegularizationConfig],
        "physics.bloch_simulation": [BlochSimulationConfig],
        "physics.compressed_sensing": [CompressedSensingConfig],
        "physics.data_consistency": [DataConsistencyConfig],
        "physics.coil_sensitivity": [CoilSensitivityConfig],
        "parallel.deepspeed": [DeepSpeedConfigSchema],
        "parallel.fsdp": [FSDPConfigSchema],
        "data": [DataConfigSchema],
        "data.augmentation": [AugmentationConfigSchema],
        "physics.digital_twin": [DigitalTwinConfig],
        "undersampling": [AccelerationConfigSchema],
        "adapters": [AdaptersConfigSchema],
        "training.operator_id": [OperatorIDConfig],
        **_MEMORY_KNOB_OWNERS(),
    }
    rec = REMOVALS[dotted]
    for cls in owners[rec.mount_path]:
        assert rec.legacy_key not in cls.model_fields, cls.__name__


def _UNREAD_KNOB_OWNERS() -> dict:  # noqa: N802
    from spectramr.config.schemas.training.dispersion_bloch_ae import DispersionBlochAEConfig
    from spectramr.config.schemas.training.federated import FederatedConfig
    from spectramr.config.schemas.training.flow import FlowConfig
    from spectramr.config.schemas.training.operator_id import OperatorIDConfig
    from spectramr.config.schemas.training.se3_navigator import SE3NavigatorConfig
    from spectramr.config.schemas.training.spectra_tta import SpectraTTAConfig
    from spectramr.config.schemas.training.vf_advanced import IBVFConfig

    return {
        "training.operator_id": [OperatorIDConfig],
        "training.flow": [FlowConfig],
        "training.se3_equivariant_navigator": [SE3NavigatorConfig],
        "training.spectra_tta": [SpectraTTAConfig],
        "training.dispersion_bloch_ae": [DispersionBlochAEConfig],
        "training.federated_config": [FederatedConfig],
        "training.ib_vf": [IBVFConfig],
    }


@pytest.mark.parametrize(
    "dotted",
    sorted(k for k, r in REMOVALS.items() if r.mount_path in _UNREAD_KNOB_OWNERS()),
)
def test_a_retired_unread_training_knob_is_refused_naming_the_removal(dotted: str) -> None:
    rec = REMOVALS[dotted]
    cls = _UNREAD_KNOB_OWNERS()[rec.mount_path][0]
    with pytest.raises(ValidationError, match=rf"`{dotted}` was removed"):
        cls(**{rec.legacy_key: 1})


def _MEMORY_KNOB_OWNERS() -> dict:  # noqa: N802
    from spectramr.config.schemas.optimization import (
        MemoryConfigSchema,
        OptimizationConfigSchema,
    )

    return {"optimization": [OptimizationConfigSchema], "optimization.memory": [MemoryConfigSchema]}


_RETIRED_MEMORY_KNOBS = (
    "optimization.memory.enable_batch_size_optimization",
    "optimization.memory.cleanup_interval",
    "optimization.memory.enable_fragmentation_mitigation",
    "optimization.optimize_batch_size_for_memory",
    "optimization.memory_cleanup_interval",
    "optimization.enable_memory_fragmentation_mitigation",
    "optimization.memory.monitoring_interval",
    "optimization.memory_monitoring_interval",
)


@pytest.mark.parametrize("dotted", _RETIRED_MEMORY_KNOBS)
def test_a_retired_memory_knob_is_refused_at_load(dotted: str) -> None:
    """PLANTED: each spelling, nested and flat, raises through the full settings load."""
    from spectramr.config.schemas.optimization import OptimizationConfigSchema

    *parents, leaf = dotted.split(".")[1:]
    doc: dict = {leaf: 1}
    for part in reversed(parents):
        doc = {part: doc}
    with pytest.raises(ValidationError, match=rf"`{dotted}` was removed"):
        OptimizationConfigSchema.model_validate(doc)


_RETIRED_SERVICE_FLAGS = (
    "enable_logging",
    "enable_checkpointing",
    "enable_profiling",
    "enable_metrics_tracking",
    "enable_visualization",
    "enable_early_stopping",
    "enable_validation",
    "enable_brain_extraction",
    "enable_co_registration",
    "enable_memory_optimization",
)


@pytest.mark.parametrize("flag", _RETIRED_SERVICE_FLAGS)
def test_a_retired_training_services_flag_is_refused_at_load(flag: str) -> None:
    """PLANTED: the `training:` block is extra="allow", so before the record each flag loaded
    as an untyped extra and switched nothing."""
    from spectramr.config.schemas.training.base import TrainingStrategyConfigSchema

    with pytest.raises(ValidationError, match=r"`training\.services` was removed"):
        TrainingStrategyConfigSchema.model_validate({"services": {flag: True}})


def test_a_mount_refuses_an_injected_removal_and_nothing_else() -> None:
    table = {"widget.old": RemovalRecord("widget.old", "2026-10-04", "Gone.", live="widget.new")}
    validator = reject_renamed_keys("widget", table={}, removals=table)
    assert validator(None, {"kept": 1}) == {"kept": 1}
    with pytest.raises(ValueError, match=r"`widget\.old` was removed.*`widget\.new`"):
        validator(None, {"old": 1})


def test_a_record_whose_mount_does_not_own_it_is_refused() -> None:
    with pytest.raises(ValueError, match="does not own"):
        RemovalRecord("a.b.c", "2026-10-04", "x", mount="a.z")


def test_a_nested_record_is_served_by_its_nested_mount() -> None:
    assert "degradation_dynamics" in removals_for_block("training.diffusion")
    assert "degradation_dynamics" not in removals_for_block("training")
    assert "artifacts" in removals_for_block("")


def test_strip_removed_keys_drops_only_listed_paths_and_leaves_the_input_alone() -> None:
    from spectramr.config.schemas.removals import strip_removed_keys

    doc = {
        "early_stopping": {"check_interval": 5, "patience": 4},
        "validation": {"schedule": {"interval_steps": 5}},
        "artifacts": {"persistent_root": "x"},
    }
    out, dropped = strip_removed_keys(doc)
    assert out == {
        "early_stopping": {"patience": 4},
        "validation": {"schedule": {"interval_steps": 5}},
    }
    assert sorted(r.legacy for r in dropped) == ["artifacts", "early_stopping.check_interval"]
    assert doc["early_stopping"]["check_interval"] == 5, "the caller's document was mutated"


@pytest.mark.parametrize("block", ["training.diffusion", "losses.diffusion"])
def test_enable_diffusion_amp_is_refused_and_says_to_delete_it(block: str) -> None:
    """Declared by ~450 arms (all false) and read by none; a stale arm must be told to drop it."""
    from spectramr.config.settings import TrainingSettings

    doc = _declaring(f"{block}.enable_diffusion_amp", False)
    with pytest.raises(ValidationError, match=r"not implemented.*Delete the key"):
        TrainingSettings(**doc)


def test_save_consolidated_best_is_refused_with_the_reason() -> None:
    from spectramr.config.schemas.base import DeepSpeedConfigSchema

    with pytest.raises(ValidationError, match="save_consolidated_best` was retired"):
        DeepSpeedConfigSchema(save_consolidated_best=True)


def test_a_retired_knob_that_was_read_does_not_claim_nothing_read_it() -> None:
    message = REMOVALS["parallel.deepspeed.save_consolidated_best"].message()
    assert "nothing read it" not in message
    assert "was retired (2026-10-10): it was read, and its behaviour is gone." in message
    assert "no separate consolidated file" in message


@pytest.mark.parametrize(
    "dotted", sorted(k for k, rec in REMOVALS.items() if not rec.was_read)
)
def test_unread_records_keep_their_message(dotted: str) -> None:
    rec = REMOVALS[dotted]
    assert rec.message().startswith(f"`{dotted}` was removed ({rec.since}): nothing read it. ")


def test_only_the_retired_read_knobs_were_read() -> None:
    assert [k for k, rec in REMOVALS.items() if rec.was_read] == [
        "model.base_diffusion_config",
        "model.denoising_model",
        "parallel.deepspeed.save_consolidated_best",
        "parallel.fsdp.buffer_dtype",
        "parallel.fsdp.limit_all_gathers",
        "parallel.fsdp.use_orig_params",
        "parallel.fsdp.activation_checkpointing",
        "data.augmentation.enable_forward_operator",
        "data.augmentation.prob_forward_operator",
        "data.augmentation.forward_operator_kwargs",
        "physics.digital_twin.max_translation",
        "physics.digital_twin.motion_amplitude",
        "physics.digital_twin.chemical_shift_pixels",
        "data.coil_maps_reference_root",
        "data.img_size",
        "data.target_size",
        "data.image_size",
        "training.acq_hypernetwork.spectral_norm",
        "physics.digital_twin.transform_seeding",
    ]


def test_strip_removed_keys_drops_a_retired_read_knob_from_a_snapshot() -> None:
    from spectramr.config.schemas.removals import strip_removed_keys

    doc = {"parallel": {"deepspeed": {"save_consolidated_best": False, "zero_stage": 3}}}
    out, dropped = strip_removed_keys(doc)
    assert out == {"parallel": {"deepspeed": {"zero_stage": 3}}}
    assert [r.legacy for r in dropped] == ["parallel.deepspeed.save_consolidated_best"]


@pytest.mark.parametrize(
    ("schema_path", "cls_name", "key"),
    [
        (
            "spectramr.config.schemas.training.bloch_manifold_dps",
            "BlochManifoldDPSConfig",
            "pretrained_score_checkpoint",
        ),
        (
            "spectramr.config.schemas.training.equivariance_conformal",
            "EquivarianceConformalConfig",
            "pretrained_reconstructor_checkpoint",
        ),
        (
            "spectramr.config.schemas.training.phys_residual_conformal",
            "PhysResidualConformalConfig",
            "pretrained_reconstructor_checkpoint",
        ),
    ],
)
def test_existence_only_prior_fields_are_refused_with_the_issue(
    schema_path: str, cls_name: str, key: str
) -> None:
    import importlib

    cls = getattr(importlib.import_module(schema_path), cls_name)
    with pytest.raises(ValidationError, match="#647"):
        cls(**{key: "x"})


@pytest.mark.parametrize(
    "key, live",
    [
        ("tissue_prior_checkpoint", "training.paired_synthesis.tissue_prior.checkpoint"),
        ("corruption_calibration_checkpoint", "training.paired_synthesis.corruption.checkpoint"),
    ],
)
def test_pmps_prior_fields_are_refused_on_the_training_block(key: str, live: str) -> None:
    # `training:` is validated by `TrainingStrategyConfigSchema`.
    from spectramr.config.schemas.training.base import TrainingStrategyConfigSchema

    with pytest.raises(ValidationError, match="#647") as exc:
        TrainingStrategyConfigSchema(**{key: "x"})
    assert live in str(exc.value)


def test_a_run_snapshot_drops_the_removed_image_count() -> None:
    """Runs written before 2026-11-13 carry the key; their snapshot must still rebuild."""
    from spectramr.config.schemas.removals import strip_removed_keys

    doc = {"logging": {"save_images_per_epoch": 8, "level": "INFO"}}
    stripped, dropped = strip_removed_keys(doc)
    assert stripped == {"logging": {"level": "INFO"}}
    assert [rec.legacy for rec in dropped] == ["logging.save_images_per_epoch"]


_WEIGHT_INIT_KEYS = (
    "apply_weight_init",
    "weight_init_type",
    "weight_init_gain",
    "weight_init_activation",
)


@pytest.mark.parametrize("key", _WEIGHT_INIT_KEYS)
def test_a_weight_init_key_is_refused_on_the_model_block(key: str) -> None:
    """The model block is ``extra="ignore"``; without the mount the key would vanish silently."""
    from spectramr.config.schemas.model import ModelConfigSchema

    assert key not in ModelConfigSchema.model_fields
    with pytest.raises(ValidationError, match=key):
        ModelConfigSchema(model_type="standard_unet", **{key: "he_normal"})


def test_a_run_snapshot_drops_the_weight_init_keys_but_keeps_model_kwargs() -> None:
    """A generator's own ``weight_init`` kwarg is live and is not a removed key."""
    from spectramr.config.schemas.removals import strip_removed_keys

    doc = {
        "model": {
            "model_type": "disentangled_mri",
            "apply_weight_init": True,
            "weight_init_type": "he_normal",
            "weight_init_gain": 1.0,
            "weight_init_activation": "relu",
            "model_kwargs": {"weight_init": "he_normal"},
        }
    }
    stripped, dropped = strip_removed_keys(doc)
    assert stripped == {
        "model": {"model_type": "disentangled_mri", "model_kwargs": {"weight_init": "he_normal"}}
    }
    assert sorted(rec.legacy_key for rec in dropped) == sorted(_WEIGHT_INIT_KEYS)


@pytest.mark.parametrize(
    "key",
    [
        "beta_start",
        "beta_end",
        "guidance_prob",
        "enable_classifier_free_guidance",
        "enable_data_consistency",
        "enforce_zero_terminal_snr",
    ],
)
def test_the_unread_flat_diffusion_knobs_are_refused(key: str) -> None:
    """Never read at the flat `training:` path; declaring one now fails at load."""
    from pydantic import ValidationError

    from spectramr.config.schemas.training.base import TrainingStrategyConfigSchema

    with pytest.raises(ValidationError, match=rf"training\.{key}` was removed"):
        TrainingStrategyConfigSchema.model_validate({key: 0.1})
