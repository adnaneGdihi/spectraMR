"""Rung-scored score-SDE engine: DSM on a score_mri backbone, validation left to the cold path.

The strategy is a namespace carrying the real ``DiffusionTrainingStrategy`` methods the engine
and its dispatch hook call; the generator is a real ``KSpaceColdDiffusionGenerator`` with the
smallest score_mri backbone.
"""

from __future__ import annotations

import types
from pathlib import Path

import pytest
import torch
from torch import nn

from spectramr.config.settings import TrainingSettings
from spectramr.data.normalization.kspace_log import compress_kspace_log, decompress_kspace_log
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics.fft_ops import ifft2c
from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies import score_sde_rung_scored as rung
from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy
from spectramr.infrastructure.training.strategies.score_sde_engine import build_score_sde_engine
from spectramr.infrastructure.training.strategies.score_sde_rung_scored import (
    RungScoredEngine,
    SenseCombinedTarget,
)
from spectramr.models.generators.kspace_cold_diffusion_generator import (
    KSpaceColdDiffusionGenerator,
)
from tests.unit.models.generators._node_support import to_node

pytestmark = pytest.mark.unit

#: experiment_72 declares one mse image loss, the objective rule (c) requires of the arm.
ARM = Path("experiments/inprogress/diffusion/experiment_72_score_based_diffusion_sde.yaml")
_C, _N = 4, 16
_KNOBS = {
    "score_mri_sigma_min": 0.01,
    "score_mri_sigma_max": 5.0,
    "score_mri_num_steps": 4,
    "score_mri_snr": 0.16,
    "score_mri_corrector_steps": 1,
    "score_mri_dc_weight": 1.0,
    "score_mri_seed": 0,
    "score_mri_channel_mult": [1, 2],
}
_NORMALIZED = {"kspace_normalized": True}


def _generator() -> KSpaceColdDiffusionGenerator:
    torch.manual_seed(0)
    return KSpaceColdDiffusionGenerator(
        in_channels=2 * _C,
        out_channels=2 * _C,
        base_channels=8,
        num_layers=2,
        time_embedding_dim=32,
        attention_type="none",
        force_pure_kspace=True,
        kspace_log_scaled=True,
        timesteps=8,
        sampling_steps=8,
        dc_method="hard",
        reverse_sampling_mode="single_call_dc",
        **to_node({"backbone_type": "score_mri", **_KNOBS}),
    )


def _maps() -> torch.Tensor:
    g = torch.Generator().manual_seed(1)
    maps = torch.randn(2, _C, _N, _N, dtype=torch.complex64, generator=g)
    return maps / maps.abs().pow(2).sum(1, keepdim=True).sqrt()


def _target() -> torch.Tensor:
    g = torch.Generator().manual_seed(2)
    return compress_kspace_log(torch.randn(2, 2 * _C, _N, _N, generator=g), channel_dim=1)


class _Strategy(types.SimpleNamespace):
    inline_losses = DiffusionTrainingStrategy.inline_losses
    folds_image_losses = DiffusionTrainingStrategy.folds_image_losses
    _compute_losses_impl = DiffusionTrainingStrategy._compute_losses_impl
    _weight_table = DiffusionTrainingStrategy._weight_table
    validation_step = DiffusionTrainingStrategy.validation_step
    _generate_validation_prediction = DiffusionTrainingStrategy._generate_validation_prediction


@pytest.fixture(scope="module")
def config() -> TrainingSettings:
    return TrainingSettings.from_yaml(ARM)


def _strategy(config: TrainingSettings, gen: nn.Module | None = None) -> _Strategy:
    s = _Strategy(
        loop_state=LoopState(),
        config=config,
        generator_model=gen if gen is not None else _generator(),
        env=types.SimpleNamespace(losses={"l2": nn.MSELoss()}),
        seen_acs=[],
    )
    for name in (
        "_declared_prediction_type",
        "_conditions_on_input",
        "_apply_builder_image_losses",
    ):
        setattr(s, name, types.MethodType(getattr(DiffusionTrainingStrategy, name), s))
    s._declare_model_input = lambda tensors, **kw: None
    s._estimate_smaps_from_acs = lambda acs, h, w: s.seen_acs.append(acs) or _maps()
    return s


def _engine(s: _Strategy) -> RungScoredEngine:
    prior = s.generator_model.score_prior
    return RungScoredEngine(prior, SenseCombinedTarget(prior))


def test_sense_combined_target_is_the_sense_image_of_the_target(config: TrainingSettings) -> None:
    s = _strategy(config)
    prior = s.generator_model.score_prior
    target = _target()
    x0 = SenseCombinedTarget(prior)(s, target, _NORMALIZED)
    # The calibration owner saw the compressed complex target, which it decompresses itself.
    acs = s.seen_acs[-1]
    assert torch.is_complex(acs) and torch.equal(
        torch.view_as_real(acs).movedim(-1, 2).flatten(1, 2), target
    )
    linear = decompress_kspace_log(target, channel_dim=1)
    coils = torch.complex(linear[:, 0::2], linear[:, 1::2])
    expected = (ifft2c(coils) * _maps().conj()).sum(1, keepdim=True)
    assert x0.shape == (2, 2, _N, _N)
    assert torch.allclose(x0, torch.cat([expected.real, expected.imag], dim=1), atol=1e-5)


def test_build_takes_over_only_the_loss_and_applies_the_prior_rules(
    config: TrainingSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = []
    monkeypatch.setattr(rung, "validate_score_prior_config", seen.append)

    class _OwnValidation(_Strategy):
        def validation_step(self, *a, **k):  # the cold path's own step stays legal
            return {}

    s = _strategy(config)
    s.__class__ = _OwnValidation
    engine = build_score_sde_engine(s)
    assert isinstance(engine, RungScoredEngine) and engine.owns_validation is False
    assert seen == [config]
    assert engine.describe()["weighting"].startswith("lambda(sigma)=sigma^2")

    class _OwnLoss(_Strategy):
        def _compute_losses_impl(self, *a, **k):
            return {}

    s.__class__ = _OwnLoss
    with pytest.raises(ConfigurationError, match="overrides"):
        build_score_sde_engine(s)


def test_the_loss_is_sigma_weighted_dsm_and_trains_only_the_score_network(
    config: TrainingSettings,
) -> None:
    s = _strategy(config)
    s._score_sde = _engine(s)
    prior = s.generator_model.score_prior
    target = _target()
    torch.manual_seed(5)
    out = DiffusionTrainingStrategy._compute_losses_impl(
        s, target, target, 0, batch_data=_NORMALIZED
    )
    loss = out["loss_total"]
    assert loss.dim() == 0 and torch.isfinite(loss)
    loss.backward()
    net_params = {id(p) for p in prior.net.parameters()}
    with_grad = [n for n, p in s.generator_model.named_parameters() if p.grad is not None]
    assert with_grad and all(
        id(dict(s.generator_model.named_parameters())[n]) in net_params for n in with_grad
    )

    x0 = prior.clean_image(target, _maps())
    torch.manual_seed(5)
    t = torch.rand(2) * (1.0 - 1e-5) + 1e-5
    sigma = prior.sde.sigma(t).view(-1, 1, 1, 1)
    x_t = x0 + sigma * torch.randn_like(x0)
    with torch.no_grad():
        expected = ((prior.denoise(x_t, t) - x0) ** 2 / sigma**2).mean()
    assert torch.allclose(loss.detach(), expected, rtol=1e-5)


@pytest.mark.parametrize("batch_data", [None, {"kspace_normalized": False}, {"kspace_scale": 1.0}])
def test_an_unnormalised_batch_is_refused(config: TrainingSettings, batch_data) -> None:
    s = _strategy(config)
    s._score_sde = _engine(s)
    with pytest.raises(ConfigurationError, match="loader-normalised"):
        DiffusionTrainingStrategy._compute_losses_impl(
            s, _target(), _target(), 0, batch_data=batch_data
        )


def test_plain_ddp_across_ranks_is_refused(
    config: TrainingSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engine calls the network outside DDP's forward, so its gradients would not reduce."""

    class _DDP(nn.Module):
        def __init__(self, module: nn.Module) -> None:
            super().__init__()
            self.module = module

    monkeypatch.setattr(rung, "DistributedDataParallel", _DDP)
    monkeypatch.setattr(rung, "validate_score_prior_config", lambda cfg: None)
    monkeypatch.setattr(rung.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(rung.dist, "get_world_size", lambda: 2)
    s = _strategy(config)
    s.generator_model = _DDP(s.generator_model)
    with pytest.raises(ConfigurationError, match="all-reduced"):
        build_score_sde_engine(s)
    ddp, s.generator_model = s.generator_model, torch.compile(s.generator_model, backend="eager")
    with pytest.raises(ConfigurationError, match="all-reduced"):
        build_score_sde_engine(s)
    s.generator_model = ddp
    monkeypatch.setattr(rung.dist, "get_world_size", lambda: 1)
    assert isinstance(build_score_sde_engine(s), RungScoredEngine)
