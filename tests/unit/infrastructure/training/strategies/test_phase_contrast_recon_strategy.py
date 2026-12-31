"""PhaseContrastReconStrategy through the production path, with a tiny model.

YAML -> TrainingSettings -> TrainingEnvironmentDirector -> TrainingStrategyFactory,
then one training step through ``train_step``'s closure and one validation pass
through ``pipelines.train._run_validation``: dispatch, the 6-D batch, the volume
assembly in ``finalize_validation`` and the loop's image capture all run as under
``train``. The DI container is not bootstrapped, so the environment's device is
whatever the default device service resolves (the GPU when one is present); the
batch is moved there, as the training loop does.
"""

from __future__ import annotations

import math
import textwrap
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from spectramr.config.settings import TrainingSettings
from spectramr.data.axis_exposure import resolve_axes_for
from spectramr.data.batch_types import BatchAdapter
from spectramr.infrastructure.builders.context import BuilderContext
from spectramr.infrastructure.physics.fft_ops import sense_forward
from spectramr.infrastructure.training.builders.director import TrainingEnvironmentDirector
from spectramr.infrastructure.training.strategies.phase_contrast_recon_strategy import (
    PhaseContrastReconStrategy,
    velocity_error,
)
from spectramr.infrastructure.training.strategies.phase_contrast_volume_validation import (
    FlowVolumeAccumulator,
)
from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
from tests.utils.container_device import container_device

GRID_X = 8


def _settings(tmp_path, extra: str = "", image_weight: float = 1.0) -> TrainingSettings:
    cfg = tmp_path / "pc.yaml"
    cfg.write_text(
        textwrap.dedent(f"""
        config_version: '1.0'
        workflow: {{regime: mri_flow, task: reconstruction}}
        model:
          model_type: flow_kt_unrolled
          model_kwargs: {{encodings: 4, cascades: 1, features: 8, layers: 2}}
        training:
          training_mode: phase_contrast_recon
          input_domain: kspace
          output_domain: image
          epochs: 1
          device: cpu
          output_dir: {tmp_path}/out
        optimization: {{optimizer: {{type: adam, learning_rate: 0.001}}}}
        losses:
          physics: {{lambda_phase_contrast_image_nmse: {image_weight}, lambda_phase_contrast_phasor: 1.0}}
        data:
          dataset_type: flow_synthetic
          loader: {{batch_size: 2}}
          phase_contrast: {{enabled: true, venc: 1.5}}
          flow_synthetic:
            enabled: true
            train_subjects: 2
            val_subjects: 1
            grid: [{GRID_X}, 12, 10]
            frames: 3
            coils: 2
            acceleration: 2.0
            center_fraction: 0.2
        validation:
          enabled: true
          loader: {{batch_size: 2}}
        logging:
          sinks: {{dir: {tmp_path}/logs}}
        {extra}
        """)
    )
    return TrainingSettings.from_yaml(str(cfg))


def _environment(settings: TrainingSettings, device: str = "cpu"):
    with container_device(device):
        director = TrainingEnvironmentDirector(BuilderContext(config=settings))
    env = director.build_environment(with_test_loader=False)
    # The DI container is not bootstrapped here; no-op services stand in for it.
    strategy = TrainingStrategyFactory().create_strategy(
        env, logging_service=MagicMock(), metrics_service=MagicMock()
    )
    return env, strategy


def test_one_training_step_and_one_validation_pass_run_end_to_end(tmp_path) -> None:
    from spectramr.pipelines.training.loop.device_feed import open_feed
    from spectramr.pipelines.training.validation.run import _run_validation

    settings = _settings(tmp_path)
    env, strategy = _environment(settings)
    assert isinstance(strategy, PhaseContrastReconStrategy)

    # As the training loop does: the feed moves the batch, then the step adapts it.
    raw = next(open_feed(env.data_loaders["train"], env.device, 0))
    batch = BatchAdapter.from_dict(raw, axes=resolve_axes_for(settings.data))
    (step,) = strategy.train_step(batch, 0, iteration=0, batch_data=batch, scaler=None)
    loss = step["closure"]()
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in env.generator.parameters() if p.requires_grad]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)

    pipeline = SimpleNamespace(
        config=settings,
        device=env.device,
        data_loaders=env.data_loaders,
        models=env.models,
        generator=env.generator,
        ema=None,
    )
    metrics = _run_validation(pipeline, strategy, iteration=1, epoch=0, logging_service=None)
    for key in (
        "val_loss",
        "val_image_nmse",
        "val_zf_image_nmse",
        "val_velocity_rmse_roi",
        "val_velocity_rmse_roi_volume",
        "val_net_flow_error",
        "val_divergence_normalised",
        "val_mass_conservation",
    ):
        assert key in metrics and math.isfinite(metrics[key]), key


def test_setup_refuses_a_validation_cap(tmp_path) -> None:
    capped = _settings(tmp_path, extra="").model_copy(deep=True)
    loader = capped.validation.loader.model_copy(update={"num_batches": 2})
    capped = capped.model_copy(
        update={"validation": capped.validation.model_copy(update={"loader": loader})}
    )
    with pytest.raises(ValueError, match="cannot be capped"):
        _environment(capped)


def test_setup_refuses_a_phasor_only_objective(tmp_path) -> None:
    with pytest.raises(ValueError, match="lambda_phase_contrast_image_nmse must be > 0"):
        _environment(_settings(tmp_path, image_weight=0.0))


def test_setup_refuses_phase_contrast_knobs_it_does_not_read(tmp_path) -> None:
    settings = _settings(tmp_path)
    pc = settings.data.phase_contrast.model_copy(update={"voxel_area": 4.0})
    data = settings.data.model_copy(update={"phase_contrast": pc})
    with pytest.raises(ValueError, match="voxel_area"):
        _environment(settings.model_copy(update={"data": data}))


def test_multi_process_backends_are_refused() -> None:
    from spectramr.infrastructure.distributed.strategy_compat import evaluate_parallel_compat

    for backend in ("ddp", "fsdp"):
        verdict = evaluate_parallel_compat(PhaseContrastReconStrategy, backend)
        assert verdict.refused, backend


def test_velocity_error_cancels_a_shared_background_and_wraps() -> None:
    g = torch.Generator().manual_seed(0)
    reference = torch.randn(2, 4, 3, 5, 4, generator=g, dtype=torch.complex64)
    background = torch.exp(1j * torch.rand(2, 4, 1, 5, 4, generator=g))
    venc = torch.tensor([[1.5, 1.5, 1.5], [2.0, 2.0, 2.0]])
    shift = 0.3  # rad on direction y only
    images = reference * background
    images[:, 2] *= math.e ** (1j * (shift + 2 * math.pi))
    err = velocity_error(images, reference * background, venc)
    expected = torch.zeros_like(err)
    expected[:, 1] = shift * venc[:, 1, None, None, None] / math.pi
    assert torch.allclose(err, expected, atol=1e-5)


@pytest.mark.parametrize(
    ("markers", "expected"),
    [
        ({"kspace_normalized": torch.tensor([True])}, {"input_raw", "input_prepared"}),
        ({"kspace_normalized": torch.tensor([False])}, set()),
        ({}, set()),
    ],
)
def test_the_snapshot_decompresses_the_input_only_after_a_normalizing_loader(markers, expected):
    """``input_raw`` is the loader's k-space: compressed exactly when its transform ran."""
    strategy = object.__new__(PhaseContrastReconStrategy)
    seen: dict = {}
    strategy.save_debug_snapshot = lambda tensors, **kwargs: seen.update(kwargs)
    volume = torch.rand(1, 2, 3, 4, 4)
    batch = SimpleNamespace(input=torch.rand(1, 2, 4, 4), **markers)
    strategy._snapshot(batch, volume, volume, step=0)
    assert seen["log_scaled_keys"]() == expected


def _with_projection(settings: TrainingSettings) -> TrainingSettings:
    from spectramr.config.schemas.validation import DivergenceProjectionConfigSchema

    scoring = settings.validation.scoring.model_copy(
        update={"divergence_projection": DivergenceProjectionConfigSchema(weight_mm2=100.0)}
    )
    validation = settings.validation.model_copy(update={"scoring": scoring})
    return settings.model_copy(update={"validation": validation})


def test_a_declared_divergence_projection_publishes_its_family_through_validation(tmp_path) -> None:
    from spectramr.pipelines.training.validation.run import _run_validation

    settings = _with_projection(_settings(tmp_path))
    env, strategy = _environment(settings)
    pipeline = SimpleNamespace(
        config=settings,
        device=env.device,
        data_loaders=env.data_loaders,
        models=env.models,
        generator=env.generator,
        ema=None,
    )
    metrics = _run_validation(pipeline, strategy, iteration=1, epoch=0, logging_service=None)
    for name in ("divergence_normalised", "mass_conservation", "velocity_rmse_roi_volume"):
        assert math.isfinite(metrics[f"val_{name}_div_projected"]), name
    assert metrics["val_divergence_normalised_div_projected"] < metrics["val_divergence_normalised"]


def test_setup_refuses_a_projection_on_a_scheme_without_three_directions(
    tmp_path, monkeypatch
) -> None:
    # The phantom loader refuses other schemes itself; a future loader would not.
    from spectramr.infrastructure.training.strategies import phase_contrast_recon_strategy as mod

    monkeypatch.setattr(mod, "encoding_directions", lambda scheme: 1)
    with pytest.raises(ValueError, match="all three velocity components"):
        _environment(_with_projection(_settings(tmp_path)))


@pytest.mark.parametrize(
    "method",
    [
        "{method: cg_sense}",
        "{method: temporal_fft, solver_params: {lam: 0.01}}",
        "{method: subspace_cg, solver_params: {mu: 0.01}, temporal_basis: {kind: fourier, components: 1}}",
    ],
)
def test_a_solver_is_scored_by_the_pass_a_network_is_scored_by(tmp_path, method: str) -> None:
    from spectramr.pipelines.training.validation.run import _run_validation

    _settings(tmp_path)
    cfg = tmp_path / "pc.yaml"
    network = "model_type: flow_kt_unrolled\n  model_kwargs: {encodings: 4, cascades: 1, features: 8, layers: 2}"
    text = cfg.read_text()
    assert network in text
    cfg.write_text(
        text.replace(
            network,
            "model_type: classical_recon\n  in_channels: 4\n  out_channels: 2\n"
            f"  model_kwargs: {method}",
        )
    )
    settings = TrainingSettings.from_yaml(str(cfg))
    env, strategy = _environment(settings)
    pipeline = SimpleNamespace(
        config=settings,
        device=env.device,
        data_loaders=env.data_loaders,
        models=env.models,
        generator=env.generator,
        ema=None,
    )
    metrics = _run_validation(pipeline, strategy, iteration=1, epoch=0, logging_service=None)
    assert metrics["val_image_nmse"] < metrics["val_zf_image_nmse"]
    solved = sum(v for k, v in metrics.items() if k.startswith("val_solver_status_"))
    assert solved > 0 and metrics["val_solver_status_nonfinite"] == 0


def test_a_condition_probe_sees_complex_images_as_they_are(tmp_path) -> None:
    from spectramr.pipelines.training.loop.device_feed import open_feed

    settings = _settings(tmp_path)
    env, strategy = _environment(settings)
    raw = next(open_feed(env.data_loaders["val"], env.device, 0))
    batch = BatchAdapter.from_dict(raw, axes=resolve_axes_for(settings.data))
    seen: dict = {}
    strategy._condition_probe = SimpleNamespace(observe=lambda **row: seen.update(row))
    strategy.validation_step(batch["input"], batch["target"], batch_data=batch, batch_idx=0)
    assert seen["maps"] == {} and seen["batch_index"] == 0
    assert seen["prediction"].is_complex()
    assert seen["prediction"].shape == seen["target"].shape == seen["input_batch"].shape


def test_a_projection_is_refused_on_single_slices(tmp_path) -> None:
    settings = _settings(tmp_path)
    _, strategy = _environment(settings)
    data = settings.data.model_copy(update={"dataset_type": "scanner_twin"})
    assert settings.validation is not None
    scoring = settings.validation.scoring.model_copy(
        update={"divergence_projection": SimpleNamespace(weight_mm2=1.0)}
    )
    validation = settings.validation.model_copy(update={"scoring": scoring})
    strategy.config = settings.model_copy(update={"data": data, "validation": validation})
    with pytest.raises(ValueError, match="needs a volume"):
        strategy._setup_strategy_specific_components()


@pytest.mark.parametrize("moving", [False, True])
def test_a_volume_trains_on_its_strided_readouts_and_validates_on_all(moving, tmp_path) -> None:
    settings = _settings(tmp_path)
    env, strategy = _environment(settings)
    kspace_grid = (4, 3, GRID_X, 12, 10)  # E, T, X, H, W
    gen = torch.Generator().manual_seed(1)
    images = torch.randn(1, *kspace_grid, dtype=torch.complex64, generator=gen)
    maps = torch.full((1, 2, GRID_X, 12, 10), 0.5**0.5, dtype=torch.complex64)
    mask = torch.ones(1, 4, 3, 1, 12, 10)
    batch = {
            "input": sense_forward(images[:, None], maps[:, :, None, None], mask[:, None]),
            "target": images, "image_ref": images, "mask": mask, "coil_maps": maps,
            "venc": torch.full((1, 3), 1.5), "velocity": torch.zeros(1, 3, 3, *kspace_grid[2:]),
            "vessel_mask": torch.ones(1, *((3,) if moving else ()), *kspace_grid[2:]), "voxel_size_mm": torch.ones(1, 3),
            "n_slices": torch.tensor([GRID_X]), "slice_index": torch.tensor([0]),
            "subject_id": ["p"],
    }  # fmt: skip
    batch = BatchAdapter.from_dict(
        {k: v.to(env.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    )
    strategy._stride, strategy._lumen_moves = 4, moving
    strategy._volumes = FlowVolumeAccumulator(moving=moving)
    strategy.loop_state = SimpleNamespace(iteration=5)
    env.generator.train()
    taken, reference = strategy._reconstruct(batch)
    assert taken.shape == reference.shape == (1, 4, 3, 2, 12, 10)
    assert torch.equal(reference, batch.get("image_ref")[..., 1::4, :, :])
    metrics = strategy.validation_step(None, None, batch_data=batch)
    assert torch.isfinite(metrics["val_loss"])
    assert strategy._last_visual_pred.shape == (1, 1, 12, 10)
    assert "val_velocity_rmse_roi_volume" in strategy.finalize_validation()
    # The same lumen in every phase, so both shapes give the error of all voxels.
    assert metrics["val_velocity_rmse_roi"].item() == pytest.approx(
        velocity_error(strategy._reconstruct(batch)[0], images, batch.get("venc")).square().mean().sqrt().item(),
        rel=1e-4,
    )  # fmt: skip
    strategy._lumen_moves = not moving
    with pytest.raises(ValueError, match="vessel_mask: the config declares"):
        strategy.validation_step(None, None, batch_data=batch)
