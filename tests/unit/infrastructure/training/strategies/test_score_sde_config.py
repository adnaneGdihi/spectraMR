"""Planted violations for the score-SDE config rules and the audit check that applies them."""

from __future__ import annotations

import types
from pathlib import Path

import pytest

from spectramr.config.settings import TrainingSettings
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.strategies.score_sde_config import (
    declared_sde,
    is_score_prior_arm,
    validate_score_prior_config,
    validate_score_sde_config,
)
from spectramr.infrastructure.validation.config_health_checker import ConfigHealthChecker
from tests.unit.models.generators._node_support import to_node

pytestmark = pytest.mark.unit

ARMS = Path("experiments/inprogress/diffusion")


def _config(
    model_type: str = "score_based_diffusion",
    model_kwargs: dict | None = None,
    dc_enabled: bool = True,
    dc_method: str = "pc_sampler_consistency",
    mask_types: tuple = ("random",),
    mask_direction: str | None = None,
) -> types.SimpleNamespace:
    kwargs = (
        {"sde_type": "vesde", "sigma_min": 0.01, "sigma_max": 50.0}
        if model_kwargs is None
        else model_kwargs
    )
    dc = types.SimpleNamespace(
        enabled=dc_enabled, method=dc_method, eval_noise_level=0.0, interval=1
    )
    return types.SimpleNamespace(
        model=types.SimpleNamespace(model_type=model_type, model_kwargs=kwargs),
        physics=types.SimpleNamespace(data_consistency=dc),
        data=types.SimpleNamespace(image_undersampling=False, acquisition=None),
        undersampling=types.SimpleNamespace(
            mask_types=list(mask_types), mask_direction=mask_direction
        ),
    )


def _check(cfg) -> object:
    return ConfigHealthChecker().check_score_sde_declaration(cfg)


def test_a_complete_declaration_passes() -> None:
    cfg = _config()
    assert declared_sde(cfg) == ("vesde", 0.01, 50.0)
    validate_score_sde_config(cfg)
    assert _check(cfg).passed


@pytest.mark.parametrize(
    ("model_kwargs", "match"),
    [
        ({"sde_type": "vpsde", "sigma_min": 0.01, "sigma_max": 50.0}, "Unknown sde_type"),
        ({"sigma_min": 0.01, "sigma_max": 50.0}, "without an sde_type"),
        ({"sde_type": "vesde", "sigma_min": 0.01}, "needs both"),
        ({"sde_type": "vesde", "sigma_min": 50.0, "sigma_max": 0.01}, "sigma_min < sigma_max"),
    ],
)
def test_an_illegal_sde_is_rejected(model_kwargs: dict, match: str) -> None:
    cfg = _config(model_kwargs=model_kwargs)
    with pytest.raises(ConfigurationError, match=match):
        declared_sde(cfg)
    result = _check(cfg)
    assert not result.passed and result.severity == "error"


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"dc_enabled": False}, "data_consistency enabled"),
        ({"dc_method": "not_a_sampler"}, "not a registered sampler"),
        ({"mask_types": ()}, "exactly one mask_types"),
        ({"mask_types": ("random", "equispaced")}, "exactly one mask_types"),
        ({"mask_direction": "diagonal"}, "mask_direction"),
        ({"mask_direction": "y"}, "'phase' or 'readout'"),
    ],
)
def test_a_config_the_engine_cannot_run_is_rejected(overrides: dict, match: str) -> None:
    cfg = _config(**overrides)
    with pytest.raises(ConfigurationError, match=match):
        validate_score_sde_config(cfg)
    assert not _check(cfg).passed


def test_other_model_types_and_discrete_arms_are_skipped() -> None:
    other = _config(model_type="mrf_tangent_score", model_kwargs={"sde_type": "vp"})
    assert declared_sde(other) == (None, None, None)
    assert _check(other).passed
    assert _check(_config(model_kwargs={}, dc_enabled=False)).passed


def test_the_audit_fails_exp96_and_passes_exp72() -> None:
    exp96 = TrainingSettings.from_yaml(ARMS / "experiment_96_sde_diffusion.yaml")
    exp72 = TrainingSettings.from_yaml(ARMS / "experiment_72_score_based_diffusion_sde.yaml")
    assert "needs both sigma_min and sigma_max" in _check(exp96).message
    assert not _check(exp96).passed
    assert _check(exp72).passed


def test_the_check_runs_in_the_full_report() -> None:
    exp96 = TrainingSettings.from_yaml(ARMS / "experiment_96_sde_diffusion.yaml")
    report = ConfigHealthChecker().run_all_checks(exp96)
    assert any(r.check_name == "score_sde_declaration" and not r.passed for r in report.results)


# ---------------------------------------------------------------------------
# The score-prior backbone (score_mri): one planted violation per rule.
# ---------------------------------------------------------------------------


def _prior_config(
    model_kwargs: dict | None = None,
    dc_method: str = "hard",
    dc_enabled: bool = True,
    image_losses: tuple = (("l2", True),),
    kspace_losses: tuple = (),
    complex_losses: tuple = (),
    reconstruction: dict | None = None,
    training: dict | None = None,
    mse_weight: float = 1.0,
    chunk_size: int | None = 1,
    discriminator_component: object = None,
    model_extra: dict | None = None,
    losses_gan: object = None,
) -> types.SimpleNamespace:
    from spectramr.config.schemas.loss import LossComponentConfig, ReconstructionLossesConfig
    from spectramr.config.schemas.training.base import TrainingStrategyConfigSchema

    def entries(spec: tuple) -> list:
        return [
            LossComponentConfig(name=n, weight=mse_weight if n == "l2" else 1.0, enabled=e)
            for n, e in spec
        ]

    lambdas = {"lambda_perceptual": 0.0, "lambda_pre_dc_kspace": 0.0, "lambda_pre_dc_acquired": 0.0}
    kwargs = {
        "backbone": {"type": "score_mri"},
        "reverse_sampling_mode": "single_call_dc",
        **(model_kwargs or {}),
    }
    return types.SimpleNamespace(
        model=types.SimpleNamespace(
            model_type="kspace_cold_diffusion",
            model_kwargs=kwargs,
            discriminator_component=discriminator_component,
            model_extra=model_extra,
        ),
        physics=types.SimpleNamespace(
            data_consistency=types.SimpleNamespace(method=dc_method, enabled=dc_enabled)
        ),
        validation=types.SimpleNamespace(loader=types.SimpleNamespace(chunk_size=chunk_size)),
        losses=types.SimpleNamespace(
            image_losses=entries(image_losses),
            kspace_losses=entries(kspace_losses),
            complex_losses=entries(complex_losses),
            reconstruction=ReconstructionLossesConfig(**{**lambdas, **(reconstruction or {})}),
            gan=losses_gan,
        ),
        training=TrainingStrategyConfigSchema.model_validate(
            {"diffusion": {"timesteps": 35}, **(training or {})}
        ),
    )


def test_the_model_kwargs_dc_copy_is_not_judged_here() -> None:
    """physics.data_consistency.method is the one owner; resolve_generator_kwargs refuses a copy
    that disagrees with it, so this rule judges the owner alone."""
    validate_score_prior_config(_prior_config())
    validate_score_prior_config(_prior_config(model_kwargs={"dc_method": "adaptive"}))


def test_a_complete_score_prior_declaration_passes() -> None:
    cfg = _prior_config()
    assert is_score_prior_arm(cfg)
    validate_score_prior_config(cfg)
    result = _check(cfg)
    assert result.passed and "rung-scored" in result.message


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"model_kwargs": {"reverse_sampling_mode": "additive"}}, "single_call_dc"),
        ({"dc_method": "soft"}, "physics.data_consistency.method"),
        ({"dc_enabled": False}, "physics.data_consistency.enabled: true"),
        ({"image_losses": (("l1", True),)}, "exactly one enabled l2"),
        ({"image_losses": (("l2", True), ("ssim", True))}, "exactly one enabled l2"),
        ({"kspace_losses": (("complex_l1", True),)}, "kspace_losses.complex_l1"),
        ({"complex_losses": (("complex_l1", True),)}, "complex_losses.complex_l1"),
        ({"reconstruction": {"lambda_pre_dc_kspace": 0.3}}, "lambda_pre_dc_kspace"),
        ({"reconstruction": {"lambda_perceptual": 10.0}}, "set each to 0.0 explicitly"),
        ({"mse_weight": 0.0}, "weight 0.0"),
        ({"chunk_size": 4}, "chunk_size: 1"),
        ({"chunk_size": None}, "chunk_size: 1"),
        ({"discriminator_component": {"name": "patch_gan"}}, "discriminator_component"),
        ({"model_extra": {"discriminator": {"model_type": "patch_gan"}}}, "model.discriminator"),
        ({"training": {"gan": {}}}, "training.gan"),
        ({"losses_gan": {"enable_adversarial": True}}, "losses.gan"),
        ({"model_kwargs": {"radial_band_gain_bands": 4}}, "radial_band_gain_bands"),
        ({"model_kwargs": {"legacy_rep_fusion": True}}, "legacy_rep_fusion"),
        (
            {"training": {"diffusion": {"timesteps": 35, "curriculum_start_timestep": 5}}},
            "training.diffusion.curriculum_start_timestep",
        ),
        (
            {"training": {"diffusion": {"timesteps": 35, "curriculum_ramp_rate": 0.0}}},
            "training.diffusion.curriculum_ramp_rate",
        ),
        (
            {"training": {"diffusion": {"timesteps": 35, "timestep_sampling_strategy": "uniform"}}},
            "training.diffusion.timestep_sampling_strategy",
        ),
        ({"training": {"curriculum_start_timestep": 1}}, "curriculum_start_timestep"),
        ({"training": {"curriculum_ramp_rate": 0.0}}, "curriculum_ramp_rate"),
        ({"training": {"timestep_sampling_strategy": "uniform"}}, "timestep_sampling_strategy"),
        (
            {"training": {"diffusion": {"timesteps": 35, "prediction_type": "epsilon"}}},
            "prediction_type",
        ),
        (
            {"training": {"diffusion": {"timesteps": 35, "condition_on_input": True}}},
            "condition_on_input",
        ),
    ],
)
def test_each_score_prior_rule_rejects_its_planted_violation(overrides: dict, match: str) -> None:
    cfg = _prior_config(**overrides)
    with pytest.raises(ConfigurationError, match=match):
        validate_score_prior_config(cfg)
    result = _check(cfg)
    assert not result.passed and result.severity == "error"


def test_disabled_losses_are_not_declared() -> None:
    validate_score_prior_config(
        _prior_config(
            image_losses=(("l2", True), ("l1", False)), kspace_losses=(("complex_l1", False),)
        )
    )


def test_a_declared_sample_prediction_is_the_trained_objective() -> None:
    validate_score_prior_config(
        _prior_config(training={"diffusion": {"timesteps": 35, "prediction_type": "sample"}})
    )


_SCORE_MRI_KNOBS = {
    "score_mri_sigma_min": 0.01,
    "score_mri_sigma_max": 5.0,
    "score_mri_num_steps": 2,
    "score_mri_snr": 0.16,
    "score_mri_corrector_steps": 1,
    "score_mri_dc_weight": 1.0,
    "score_mri_seed": 0,
    "score_mri_channel_mult": [1, 2],
}


@pytest.mark.parametrize(
    "extra", [{}, {"radial_band_gain_bands": 4}, {"legacy_rep_fusion": True}], ids=str
)
def test_the_refused_knobs_are_exactly_the_untrained_modules(extra: dict) -> None:
    """Each refused knob builds parameters outside the prior's network; the legal seat builds none."""
    from spectramr.models.generators.kspace_cold_diffusion_generator import (
        KSpaceColdDiffusionGenerator,
    )

    gen = KSpaceColdDiffusionGenerator(
        in_channels=8,
        out_channels=8,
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
        num_contrasts=3,
        **to_node({"backbone_type": "score_mri", **_SCORE_MRI_KNOBS}),
        **extra,
    )
    net = {id(p) for p in gen.score_prior.net.parameters()}
    outside = [n for n, p in gen.named_parameters() if id(p) not in net]
    assert bool(outside) is bool(extra)
