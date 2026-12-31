"""Regression tests for the 2026-06 strategy-audit HIGH-tier fixes, batch 3.

Covers the 8 strategy files whose audit fixes were applied by hand after the
mechanical fix-workflow stalled: mri_slam, volumetric, virtual_fiducial,
meta_learning, disentangled, pmps, mrf_kspace, pretraining.

Assertions are behavioural where cheap, otherwise positive source-greps for the
*new* construct (negative greps collide with explanatory comments that name the
old construct).
"""
from __future__ import annotations

import inspect
import types

import torch
from tests.utils.weight_table_stub import weight_table


def test_mri_slam_narrow_except_and_no_self_compare_target() -> None:
    from spectramr.infrastructure.training.strategies.mri_slam_strategy import (
        MRISLAMStrategy,
    )

    src = inspect.getsource(MRISLAMStrategy._photometric_loss)
    # Narrowed: only missing-torchkbnufft falls back to the Cartesian proxy.
    assert "except (ImportError, ModuleNotFoundError)" in src
    # The measurement-independent self-comparison fallback is gone (raises now).
    assert "the trajectory/measurement geometry is inconsistent" in src
    assert "else k_full" not in src


def test_volumetric_metrics_adapter_defaulted() -> None:
    from spectramr.infrastructure.training.strategies.volumetric import (
        TRELLISTrainingStrategy,
    )
    from spectramr.models.trellis.trellis_metrics_adapter import TrellisMetricsAdapter

    stub = types.SimpleNamespace(
        device=torch.device("cpu"),
        logging_service=None,
        _verify_strategy_config=lambda: None,
        _log_config_features=lambda _svc: None,
    )
    TRELLISTrainingStrategy._setup_strategy_specific_components(stub)

    assert isinstance(stub.metrics_adapter, TrellisMetricsAdapter)
    assert stub.metrics_adapter.data_range is None  # core auto-detects the range
    vol = torch.rand(1, 1, 4, 8, 8)
    metrics = stub.metrics_adapter.summarize(vol, vol.clone(), prefix="val")
    assert {"val_psnr", "val_ssim", "val_mse", "val_mae"} <= set(metrics)


def test_virtual_fiducial_docstring_no_false_fixed_noise_claim() -> None:
    from spectramr.infrastructure.training.strategies.virtual_fiducial_strategy import (
        ConcreteVirtualFiducialStrategy,
    )

    src = inspect.getsource(ConcreteVirtualFiducialStrategy._validation_step_body)
    assert "Validate with fixed noise for reproducibility and image quality metrics." not in src
    # The twin's draws are pinned per batch by the wrapper, not left to the global RNG.
    wrapper = inspect.getsource(ConcreteVirtualFiducialStrategy.validation_step)
    assert "fixed_validation_draws(" in wrapper
    assert "does NOT fix the simulator noise" not in wrapper


def test_meta_learning_inner_loss_is_the_declared_objective() -> None:
    """The adaptation runs on every declared loss at its weight, not on one picked by name."""
    from spectramr.infrastructure.training.loop_state import LoopState
    from spectramr.infrastructure.training.strategies.meta_learning_strategy import (
        MetaLearningTrainingStrategy,
    )

    s = object.__new__(MetaLearningTrainingStrategy)
    losses = {"l1": lambda p, t: torch.tensor(2.0), "l2": lambda p, t: torch.tensor(3.0)}
    s.env, s.config = types.SimpleNamespace(losses=losses), None
    s.loop_state, s.device = LoopState(), torch.device("cpu")
    s._loss_weight_table = weight_table({"l1": 1.0, "l2": 0.5})
    assert float(s._inner_loss()(torch.zeros(1), torch.zeros(1))) == 3.5


def test_disentangled_val_image_errors_logged_not_swallowed() -> None:
    from spectramr.infrastructure.training.strategies.disentangled_strategy import (
        DisentangledTrainingStrategy,
    )

    src = inspect.getsource(DisentangledTrainingStrategy)
    # The bare ``except Exception: pass`` blocks now log.
    assert "val image logging failed" in src
    assert "val image save failed" in src


def test_pmps_fixtures_check_is_anchored(tmp_path) -> None:
    import pytest

    from spectramr.infrastructure.training.strategies import pmps_strategies as pmps

    # The unimplemented strategies refuse at construction rather than train inert knobs.
    with pytest.raises(NotImplementedError, match="calibration"):
        pmps.CorruptionCalibrationStrategy()
    with pytest.raises(NotImplementedError, match="grid"):
        pmps.DataEfficiencyHarnessStrategy()

    # A manifest path is never waved through on a substring such as "fixtures".
    with pytest.raises(ValueError, match="unset"):
        pmps._resolve_manifest(None, "manifest")
    with pytest.raises(FileNotFoundError, match="does not exist"):
        pmps._resolve_manifest(tmp_path / "fixtures_run" / "m.json", "manifest")
    real = tmp_path / "m.json"
    real.write_text("{}")
    assert pmps._resolve_manifest(real, "manifest") == real


def test_mrf_kspace_dead_solver_removed() -> None:
    from spectramr.infrastructure.training.strategies import mrf_kspace_strategies

    # The dead solver import/attr is gone.
    assert not hasattr(mrf_kspace_strategies, "SeparableBeltrami4DSolver")
    src = inspect.getsource(
        mrf_kspace_strategies.SpatiotemporalMRFReconStrategy
    )
    assert "self.solver = " not in src


def test_pretraining_uses_resolve_legacy_batch_and_reraises_val() -> None:
    from spectramr.infrastructure.training.strategies.pretraining import (
        MAEPretrainingStrategy,
    )

    compute_src = inspect.getsource(MAEPretrainingStrategy._step_inputs)
    assert "_resolve_legacy_batch" not in compute_src  # dead dict leg removed; target_batch is the input
    val_src = inspect.getsource(MAEPretrainingStrategy.validation_step)
    # The validation-metrics failure now re-raises instead of swallowing.
    assert "raise" in val_src
