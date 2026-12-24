"""SPEC-LIFECYCLE-001 lane E: the legacy compression export is gone and its refusals have no owner left.

Rewritten on purpose: this file pinned the retired in-run export (per-tensor INT8 that also rounded
physics modules, two EMA refusals, an unloadable ``compressed_model.pt``); it now pins their absence.
"""

import importlib

import pytest

from spectramr.config.settings import TrainingSettings

ARM = "experiments/inprogress/efficiency/experiment_96_model_pruning_&_quantization.yaml"


def test_the_service_module_and_its_artifact_are_gone() -> None:
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("spectramr.infrastructure.inference.compression_export")


def test_the_post_run_hook_and_both_ema_refusals_are_gone() -> None:
    from spectramr.pipelines.training import post_run
    from spectramr.pipelines.training.pipeline import admission, execute

    for module in (post_run, admission, execute):
        assert not hasattr(module, "_maybe_run_compression_export")
        assert not hasattr(module, "_refuse_compression_with_ema")


def test_training_settings_has_no_compression_field() -> None:
    assert "compression" not in TrainingSettings.model_fields


def test_experiment_96_trains_fp32_and_keeps_its_normalization_flags() -> None:
    cfg = TrainingSettings.from_yaml(ARM)
    assert cfg.data.processing.enable_kspace_normalization is False  # RESULTS: unchanged
    assert cfg.data.processing.enable_image_normalization is False
    assert cfg.ema is not None and cfg.ema.enabled is False
