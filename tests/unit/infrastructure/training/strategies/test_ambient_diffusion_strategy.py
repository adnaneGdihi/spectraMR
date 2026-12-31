r"""Tests for the Ambient Diffusion reconstruction strategy (Phase B step 5).

Ambient Diffusion (Daras et al. 2023; Aali et al. MRI A-DPS) learns a clean prior
from undersampled k-space alone by lifting the SSDU Λ/Θ split onto a diffusion
model. The pure core ``ambient_diffusion_step`` runs the diffusion forward
(noise → eps → x₀) on the Λ zero-filled surrogate; the held-out Θ consistency
(``ambient_consistency_residual``) supervises x₀ against the measurement.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from spectramr.config.settings import TrainingSettings
from spectramr.core.metrics.coil_manifold import as_interleaved
from spectramr.data.batch_types import BatchAdapter
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.ambient_diffusion_strategy import (
    AmbientDiffusionStrategy,
    ambient_diffusion_step,
)
from spectramr.infrastructure.training.strategies.ambient_measurement import (
    read_measurement,
    sample_image,
)
from spectramr.infrastructure.training.strategies.diffusion import (
    DiffusionTrainingStrategy,
)
from spectramr.infrastructure.training.strategies.mixins.validation_context import fold_depth
from spectramr.infrastructure.validation.config_health.checker import ConfigHealthChecker
from spectramr.models.generators.score_based_diffusion_generator import (
    ScoreBasedDiffusionGenerator,
)
from spectramr.models.losses.ambient_consistency_loss import ambient_consistency_residual
from tests.fixtures.self_supervised_batches import build_strategy, real_batches
from tests.utils.tiny_children import build_with_module

ARM = Path(__file__).parents[5] / "experiments/inprogress/diffusion/ambient_adps_m4raw_r8.yaml"


def _tiny_score_gen():
    torch.manual_seed(0)
    return build_with_module(
        ScoreBasedDiffusionGenerator, nn.Conv2d(1, 1, 3, padding=1), timesteps=10, in_channels=1, device="cpu"
    )


def test_ambient_step_shapes_and_grad():
    gen = _tiny_score_gen()
    x_start = torch.randn(1, 1, 16, 16)
    t = torch.randint(0, 10, (1,))
    noise = torch.randn_like(x_start)
    eps_pred, x0_pred, x_t = ambient_diffusion_step(
        gen._model_forward, gen._predict_start_from_noise, gen.q_sample, x_start, t, noise
    )
    assert eps_pred.shape == x0_pred.shape == x_start.shape
    assert x0_pred.requires_grad

    # x_t is returned, not discarded, because it is the tensor the network is
    # fed and the strategy owes it to the debug-snapshot contract
    # (non-negotiable 14). Recomputing q_sample at the call site to recover it
    # would duplicate work every training step.
    assert torch.equal(x_t, gen.q_sample(x_start, t, noise)), (
        "the returned x_t must be the tensor the model actually received"
    )


def test_ambient_objective_trains_the_network():
    """Mechanism fires: denoise + held-out Θ consistency push gradient into the net."""
    gen = _tiny_score_gen()
    x_start = torch.randn(1, 1, 16, 16)
    t = torch.randint(0, 10, (1,))
    noise = torch.randn_like(x_start)
    eps_pred, x0_pred, _x_t = ambient_diffusion_step(
        gen._model_forward, gen._predict_start_from_noise, gen.q_sample, x_start, t, noise
    )
    y = fft2c(torch.complex(x_start, torch.zeros_like(x_start)))
    theta = torch.zeros(1, 1, 16, 16)
    theta[..., ::2] = 1.0
    loss = nn.functional.mse_loss(eps_pred, noise) + ambient_consistency_residual(x0_pred, y, theta)
    assert loss.requires_grad and float(loss.detach()) > 0
    gen.zero_grad(set_to_none=True)
    loss.backward()
    grad_sq = sum(float(p.grad.pow(2).sum()) for p in gen.parameters() if p.grad is not None)
    assert grad_sq > 0.0


def test_strategy_extends_diffusion():
    assert issubclass(AmbientDiffusionStrategy, DiffusionTrainingStrategy)


def test_strategy_wires_ambient_mechanism():
    import inspect

    src = inspect.getsource(AmbientDiffusionStrategy)
    assert "split_acquired_mask" in src  # SSDU Λ/Θ split lifted onto diffusion
    terms = AmbientDiffusionStrategy._own_terms.__globals__["own_terms"]
    assert "ambient_consistency" in inspect.getsource(terms).lower()
    assert "theta" in src.lower()


def test_it_declares_its_own_loss_ownership() -> None:
    """Issue #1918: its objective regresses the NOISE (mse_loss(eps_pred, noise)), not the target.

    Read off ``__dict__``, never the inherited value: this class sits under
    ``DiffusionTrainingStrategy``, whose ``folds_image_losses = True`` is truthful for ITSELF and
    becomes a lie the moment a subclass replaces ``_compute_losses_impl``. An
    inherited True makes the audit's ``image_losses_reach_the_objective`` witness
    PASS every declared ``losses.image_losses`` entry on this strategy's arms
    while the training step discards them.
    """
    assert AmbientDiffusionStrategy.__dict__["folds_image_losses"] is False
    assert AmbientDiffusionStrategy.__dict__["inline_losses"] == frozenset()


# ---------------------------------------------------------------------------
# #2786: the ambient split stream is per rank and survives a resume
# ---------------------------------------------------------------------------


def _ambient_on_rank(monkeypatch, rank: int | None) -> AmbientDiffusionStrategy:
    """The real ``__init__`` over a minimal config, without building the model."""
    from spectramr.core import data_rank

    ambient = SimpleNamespace(
        theta_fraction=0.4, ambient_weight=1.0, denoise_weight=1.0, split_seed=3
    )
    config = SimpleNamespace(training=SimpleNamespace(ambient=ambient))
    monkeypatch.setattr(data_rank, "distributed_rank", lambda: rank)

    def bare_init(self, env=None, device=None, **kwargs):
        self.config = config
        self.env = SimpleNamespace(generator=None, discriminator=None, losses={})

    monkeypatch.setattr(DiffusionTrainingStrategy, "__init__", bare_init)
    return AmbientDiffusionStrategy()


def _ambient_split(strategy: AmbientDiffusionStrategy) -> torch.Tensor:
    from spectramr.infrastructure.training.strategies.ssdu_strategy import split_acquired_mask

    acquired = torch.zeros(1, 1, 16, 16)
    acquired[..., ::2] = 1.0
    return split_acquired_mask(acquired, theta_fraction=0.4, generator=strategy._ambient_rng)[1]


def test_two_ranks_draw_different_ambient_splits(monkeypatch) -> None:
    rank0, rank1 = _ambient_on_rank(monkeypatch, 0), _ambient_on_rank(monkeypatch, 1)
    assert not torch.equal(_ambient_split(rank0), _ambient_split(rank1))


def test_a_resume_continues_the_ambient_split_stream(monkeypatch) -> None:
    saved = _ambient_on_rank(monkeypatch, None)
    _ambient_split(saved)  # advance past the seed, so a replay cannot pass
    state = saved.strategy_state_dict()
    expected = _ambient_split(saved)

    resumed = _ambient_on_rank(monkeypatch, None)
    resumed.load_strategy_state_dict(state)
    assert torch.equal(_ambient_split(resumed), expected)


def _coil_measurement(coils: int = 4, n: int = 16, *, rows: int = 2):
    """``(fields, image, maps)``: an undersampled four-coil batch with unit-power maps."""
    torch.manual_seed(1)
    image = torch.complex(torch.randn(rows, 1, n, n), torch.randn(rows, 1, n, n))
    maps = torch.complex(torch.randn(rows, coils, n, n), torch.randn(rows, coils, n, n))
    maps = maps / maps.abs().pow(2).sum(1, keepdim=True).sqrt()
    mask = torch.zeros(rows, 1, n, n)
    mask[..., ::2] = 1.0
    full = fft2c(maps * image)
    fields = {
        "input": as_interleaved(full * mask),
        "target": as_interleaved(full),
        "measured_kspace": as_interleaved(full * mask),
        "mask": mask,
        "sensitivity_complex": maps,
        "file_id": [f"v{i}" for i in range(rows)],
        "slice_index": torch.zeros(rows, dtype=torch.long),
    }
    return fields, image, maps


def _bare_strategy(gen) -> AmbientDiffusionStrategy:
    strategy = object.__new__(AmbientDiffusionStrategy)
    strategy.env = SimpleNamespace(generator=gen, losses=None)
    strategy.config = SimpleNamespace(losses=None)
    strategy.loop_state = LoopState()
    strategy.theta_fraction, strategy.ambient_weight, strategy.denoise_weight = 0.4, 1.0, 1.0
    strategy._split_root, strategy._ambient_rng = 0, torch.Generator().manual_seed(0)
    strategy._declare_model_input = lambda *a, **k: None
    return strategy


def _complex_image_gen(**kwargs):
    torch.manual_seed(0)
    net = nn.Conv2d(2, 2, 3, padding=1)
    return build_with_module(
        ScoreBasedDiffusionGenerator, net, timesteps=10, in_channels=2, device="cpu", **kwargs
    )


def test_every_coil_of_the_measurement_is_read():
    fields, _, maps = _coil_measurement()
    got = read_measurement(BatchAdapter.from_dict(fields), fields["input"])
    assert torch.equal(as_interleaved(got.y), fields["measured_kspace"])
    assert torch.equal(got.maps, maps) and torch.equal(got.acquired, fields["mask"])


def test_several_coils_without_maps_are_refused():
    fields, _, _ = _coil_measurement()
    del fields["sensitivity_complex"]
    with pytest.raises(ValueError, match="complex coil maps"):
        read_measurement(BatchAdapter.from_dict(fields), fields["input"])


def test_a_batch_without_the_measurement_is_refused():
    img = torch.zeros(1, 2, 8, 8)
    with pytest.raises(ValueError, match="measured k-space"):
        read_measurement(BatchAdapter.from_dict({"input": img, "target": img}), img)


def test_the_true_image_has_no_held_out_error_on_any_coil():
    """The consistency term is zero at the truth, and not when the maps are left out."""
    fields, image, _ = _coil_measurement()
    gen = _complex_image_gen()
    gen._predict_start_from_noise = lambda x_t, t, eps: as_interleaved(image)
    strategy = _bare_strategy(gen)
    measurement = read_measurement(BatchAdapter.from_dict(fields), fields["input"])
    assert strategy._ambient_objective(measurement)["loss_ambient_consistency"] < 1e-10
    no_maps = measurement._replace(maps=torch.ones_like(measurement.maps))
    assert strategy._ambient_objective(no_maps)["loss_ambient_consistency"] > 1e-2


@pytest.mark.parametrize("coils", [1, 4])
def test_the_training_loss_reaches_the_network(coils):
    fields, _, _ = _coil_measurement(coils)
    gen = _complex_image_gen()
    out = _bare_strategy(gen)._compute_losses_impl(
        fields["input"], fields["target"], 0, batch=BatchAdapter.from_dict(fields)
    )
    out["g_total_loss"].backward()
    assert out["loss_ambient_consistency"] > 0
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in gen.parameters())


def test_the_posterior_sample_fits_the_measurement_of_every_coil():
    fields, _, _ = _coil_measurement()
    gen = _complex_image_gen(inference_sampler="dds", sampling_steps=5)
    m = read_measurement(BatchAdapter.from_dict(fields), fields["input"])
    image = sample_image(gen, m)
    assert image.shape == (2, 2, 16, 16)
    residual = m.acquired * fft2c(m.maps * torch.complex(image[:, :1], image[:, 1:])) - m.y
    assert residual.norm() < 0.1 * m.y.norm()


def test_the_real_arm_scores_one_repeatable_sample_at_the_loaders_mask(monkeypatch):
    monkeypatch.setenv("FORCE_CPU", "true")
    config = TrainingSettings.from_yaml(str(ARM))
    small = {"type": "enhanced_deep_unet", "params": {"features": [8, 16], "time_dim": 16}}
    model = config.model.model_copy(
        update={"model_kwargs": {**config.model.model_kwargs, "denoising_model": small}}
    )
    config = config.model_copy(update={"model": model})
    _, batch = real_batches(config, coils=4, shape=(64, 64))
    batch.metadata.update(file_id=["a", "b"], slice_index=torch.tensor([3, 4]))
    strategy = build_strategy(config)
    gen = strategy.generator_model
    # The production builder reads both from training.diffusion.
    gen._sampler_name, gen._sampling_steps, sampled = "dds", 2, []
    run = gen.sample
    gen.sample = lambda **kw: sampled.append(kw["mask"]) or run(**kw)
    first, second = (
        strategy.validation_step(batch["input"], batch["target"], batch_data=batch, batch_idx=3)
        for _ in range(2)
    )
    for key in ("val_psnr", "val_zf_psnr", "val_zf_ssim", "val_loss"):
        assert torch.isfinite(torch.as_tensor(first[key])) and first[key] == second[key], key
    assert len(sampled) == 2 and torch.equal(sampled[0], fold_depth(batch["mask"])[0].float())
    assert strategy._last_visual_pred.shape == strategy._last_visual_target.shape


def _built_with_data(monkeypatch, dataset_type: str, processing_mode: str):
    ambient = SimpleNamespace(
        theta_fraction=0.4, ambient_weight=1.0, denoise_weight=1.0, split_seed=0
    )
    data = SimpleNamespace(
        dataset_type=dataset_type, coils=SimpleNamespace(processing_mode=processing_mode)
    )
    config = SimpleNamespace(training=SimpleNamespace(ambient=ambient), data=data)

    def bare_init(self, env=None, device=None, **kwargs):
        self.config = config

    monkeypatch.setattr(DiffusionTrainingStrategy, "__init__", bare_init)
    return AmbientDiffusionStrategy()


def test_construction_refuses_a_loader_that_combines_coils_to_a_magnitude_image(monkeypatch):
    with pytest.raises(ValueError, match="complex measured k-space"):
        _built_with_data(monkeypatch, "kspace", "rss_image")


def test_construction_accepts_a_loader_that_delivers_complex_kspace(monkeypatch):
    assert _built_with_data(monkeypatch, "kspace", "none") is not None


@pytest.mark.parametrize("bridges", [True, False])
def test_the_domain_checks_accept_kspace_only_from_a_strategy_that_adjoints_it(monkeypatch, bridges):
    monkeypatch.setattr(AmbientDiffusionStrategy, "feeds_measurement_adjoint", bridges)
    config = TrainingSettings.from_yaml(str(ARM))
    checker = ConfigHealthChecker()
    assert checker.check_data_model_compatibility(config).passed is bridges
    assert checker.check_workflow_dataset_signal_domain(config).passed is bridges
