"""The Tier-2 probe runs what a score-prior generator trains (DSM) and validates (no-grad sampling)."""

import types

import pytest
import torch

from spectramr.infrastructure.validation.forward_probe import synthetic_forward_probe
from spectramr.infrastructure.validation.score_prior_probe import (
    PROBE_SAMPLER_STEPS,
    score_prior_probe,
)
from spectramr.models.generators.kspace_cold_diffusion_generator import (
    KSpaceColdDiffusionGenerator,
)
from tests.unit.models.generators._node_support import to_node
from tests.utils.data_config_stub import DataConfigStub

_COILS = 4
_KWARGS = to_node({
    "backbone_type": "score_mri",
    "force_pure_kspace": True,
    "timesteps": 8,
    "sampling_steps": 8,
    "dc_method": "hard",
    "attention_type": "none",
    "base_channels": 8,
    "num_layers": 2,
    "reverse_sampling_mode": "single_call_dc",
    "condition_with_smaps": False,
    "kspace_geometry_planes": [],
    "score_mri_sigma_min": 0.01,
    "score_mri_sigma_max": 5.0,
    "score_mri_num_steps": 50,
    "score_mri_snr": 0.16,
    "score_mri_corrector_steps": 1,
    "score_mri_dc_weight": 1.0,
    "score_mri_seed": 0,
    "score_mri_channel_mult": [1, 2],
})


def _cfg() -> types.SimpleNamespace:
    model = types.SimpleNamespace(
        model_type="kspace_cold_diffusion",
        in_channels=2 * _COILS,
        out_channels=2 * _COILS,
        model_kwargs=dict(_KWARGS),
    )
    return types.SimpleNamespace(
        model=model, data=DataConfigStub(patch_size=[16, 16], batch_size=2)
    )


def _model() -> KSpaceColdDiffusionGenerator:
    torch.manual_seed(0)
    return KSpaceColdDiffusionGenerator(
        in_channels=2 * _COILS, out_channels=2 * _COILS, kspace_log_scaled=False, **_KWARGS
    ).train()


def _probe(model, prior):
    return score_prior_probe(
        model,
        prior,
        in_channels=2 * _COILS,
        patch_size=[16, 16],
        batch_size=2,
        device="cpu",
        model_type="kspace_cold_diffusion",
        t0=0.0,
    )


def test_the_audit_probe_passes_a_score_prior_arm_through_its_real_paths():
    result = synthetic_forward_probe(_cfg(), device="cpu")
    assert result.passed, result.message
    assert "DSM backward" in result.message
    assert f"{PROBE_SAMPLER_STEPS} sampler steps" in result.message


def test_without_the_route_the_grad_mode_probe_fails_on_a_score_prior(monkeypatch):
    """PLANTED: the generic probe's grad-mode forward is refused by the sampling-only backbone."""
    monkeypatch.setattr(KSpaceColdDiffusionGenerator, "score_prior", property(lambda self: None))
    assert not synthetic_forward_probe(_cfg(), device="cpu").passed


def test_the_sampler_is_shortened_only_for_the_probe_and_restored():
    model = _model()
    prior = model.score_prior
    sde = prior.sde
    assert _probe(model, prior).passed
    assert prior.num_steps == 50 and prior.sde is sde and model.training


def test_a_denoiser_cut_off_from_the_network_is_reported():
    """PLANTED: a DSM path that never reaches the score network must not pass."""
    model = _model()
    prior = model.score_prior
    prior.denoise = lambda x_t, t: x_t.detach() * 0.0
    result = _probe(model, prior)
    assert not result.passed and result.category == "dead_loss"
    assert "reached no score-network parameter" in result.message


def test_a_prior_without_a_step_count_declares_the_skip(caplog):
    model = _model()
    prior = model.score_prior
    del prior.num_steps
    with caplog.at_level("WARNING"):
        result = _probe(model, prior)
    assert result.passed and result.category == "no_probe"
    assert "sampling forward SKIPPED" in result.message
    assert any("SKIPPED" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("bad", [float("nan")])
def test_a_non_finite_dsm_loss_fails(bad):
    model = _model()
    prior = model.score_prior
    prior.denoise = lambda x_t, t: x_t * bad
    result = _probe(model, prior)
    assert not result.passed and result.category == "nan_in_loss"
