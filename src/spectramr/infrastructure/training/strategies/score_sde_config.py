"""Config-only rules of the score-SDE path, shared by the engine build and the static audit.

The engine (``score_sde_engine.build_score_sde_engine``) and the health check
``score_sde_declaration`` both call :func:`validate_score_sde_config`, so a YAML that cannot
build is rejected when it loads and the two never drift. A score prior in the seat of a cold
backbone (``BackboneCapabilities.trains_by_score_matching``) has its own rule set,
:func:`validate_score_prior_config`, called by the rung-scored engine and the same check.
"""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.child_node import child_type
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics.line_axis import LINE_AXIS_DIM, line_axis_for
from spectramr.models.diffusion.samplers import SamplerRegistry
from spectramr.models.diffusion.score_sde.sde_spec import resolve_sde
from spectramr.models.losses.weights import canonical_loss_name

#: Registry names of the generator that reads ``sde_type``/``sigma_min``/``sigma_max``.
SCORE_SDE_MODEL_TYPES = frozenset(
    {"score_based_diffusion", "score_based_diffusion_generator", "score_based_unet"}
)

#: ``training.*`` / ``training.diffusion.*`` fields read only by the cold loss path, which the
#: rung-scored engine bypasses.
_COLD_LOSS_PATH_FIELDS = frozenset(
    {"curriculum_start_timestep", "curriculum_ramp_rate", "timestep_sampling_strategy"}
)
_PRE_DC_LAMBDAS = ("lambda_pre_dc_kspace", "lambda_pre_dc_acquired", "lambda_perceptual")
#: ``model_kwargs`` that make the generator build a parameterised module after the backbone,
#: which the DSM objective never trains (measured: each adds parameters outside the prior).
_UNTRAINED_MODULE_KNOBS = ("radial_band_gain_bands", "legacy_rep_fusion")
#: Noise comes from one generator per backbone forward, so results are defined at this size.
SCORE_PRIOR_VALIDATION_CHUNK_SIZE = 1


def objective_refusals(prediction_type: str | None, condition_on_input: bool) -> None:
    """Raise when the declared diffusion objective is not the unconditional denoiser DSM trains."""
    if prediction_type not in (None, "sample"):
        raise ConfigurationError(
            f"training.diffusion.prediction_type={prediction_type!r} is not what the score-SDE "
            "path trains: the network is a denoiser (sample prediction)."
        )
    if condition_on_input:
        raise ConfigurationError(
            "The score-SDE path trains an unconditional prior and conditions through data "
            "consistency at sampling; remove training.diffusion.condition_on_input."
        )


def is_score_prior_arm(config: Any) -> bool:
    """Whether ``model.model_kwargs.backbone_type`` registers ``trains_by_score_matching``."""
    from spectramr.models.generators.backbone_capabilities import score_prior_backbones

    kwargs = config.model.model_kwargs or {}
    return child_type(kwargs, "backbone", "") in score_prior_backbones()


def _enabled(entries: Any) -> list[Any]:
    return [entry for entry in entries or [] if entry.enabled]


def _declared_training_fields(training: Any) -> set[str]:
    return set(training.model_fields_set) | set(training.model_extra or {})


def validate_score_prior_config(config: Any) -> None:
    """Raise ``ConfigurationError`` on any config the rung-scored score prior cannot honour."""
    kwargs = config.model.model_kwargs or {}
    backbone = child_type(kwargs, "backbone", "") or None
    for rule in (_sampling_rules, _loss_rules, _build_rules, _training_rules):
        message = rule(config, kwargs)
        if message is not None:
            raise ConfigurationError(f"backbone_type: {backbone}: {message}")
    diffusion = config.training.diffusion
    if diffusion is None:
        return
    declared_type = (
        diffusion.prediction_type if "prediction_type" in diffusion.model_fields_set else None
    )
    objective_refusals(
        None
        if declared_type is None
        else str(getattr(declared_type, "value", declared_type)).lower(),
        diffusion.condition_on_input is True,
    )


def _sampling_rules(config: Any, kwargs: dict[str, Any]) -> str | None:
    mode = kwargs.get("reverse_sampling_mode")
    if mode != "single_call_dc":
        return (
            "it runs its own PC chain at the measurement's rung; a multi-step cold loop would "
            f"call it per timestep. Declare model_kwargs.reverse_sampling_mode: single_call_dc "
            f"(got {mode!r})."
        )
    if not config.physics.data_consistency.enabled:
        return (
            "it is followed by the generator's hard DC, the only layer that pins the measured "
            "bins; declare physics.data_consistency.enabled: true (got false)."
        )
    # physics.data_consistency owns the method; misplaced_model_kwargs refuses a model_kwargs copy.
    methods = {"physics.data_consistency.method": config.physics.data_consistency.method}
    off = {key: value for key, value in methods.items() if value != "hard"}
    if off:
        return (
            "it is followed by the generator's hard DC, the only layer that pins the measured "
            f"bins; declare hard for {sorted(off)} (got {off})."
        )
    chunk = config.validation.loader.chunk_size
    if chunk != SCORE_PRIOR_VALIDATION_CHUNK_SIZE:
        return (
            "its noise is drawn per forward, so a slice's sample depends on its place in the "
            f"chunk; declare validation.loader.chunk_size: {SCORE_PRIOR_VALIDATION_CHUNK_SIZE} "
            f"(got {chunk!r})."
        )
    return None


def _loss_rules(config: Any, kwargs: dict[str, Any]) -> str | None:
    del kwargs
    losses = config.losses
    image = _enabled(losses.image_losses)
    if len(image) != 1 or canonical_loss_name(image[0].name) != canonical_loss_name("l2"):
        return (
            "it trains by DSM, the sigma^-2-weighted L2 on the Tweedie denoiser; "
            "losses.image_losses must hold exactly one enabled l2 entry, got "
            f"{[entry.name for entry in image]}."
        )
    if not image[0].weight > 0:
        return f"the DSM mse entry has weight {image[0].weight!r}; it must be > 0."
    unread = [f"kspace_losses.{e.name}" for e in _enabled(losses.kspace_losses)]
    unread += [f"complex_losses.{e.name}" for e in _enabled(losses.complex_losses)]
    if unread:
        return f"losses {unread} are not read by the DSM objective; remove them."
    reconstruction = losses.reconstruction
    lambdas = (
        [] if reconstruction is None else [n for n in _PRE_DC_LAMBDAS if getattr(reconstruction, n)]
    )
    if lambdas:
        return (
            f"losses.reconstruction {lambdas} are not read by the DSM objective; set each to "
            "0.0 explicitly (the schema default is not 0)."
        )
    adversarial = {
        "model.discriminator_component": config.model.discriminator_component,
        "model.discriminator": (config.model.model_extra or {}).get("discriminator"),
        "training.gan": config.training.gan,
        "losses.gan": losses.gan,
    }
    declared = sorted(key for key, value in adversarial.items() if value)
    if declared:
        return (
            f"{declared} configure a critic, whose step would run the full PC chain on every "
            "training batch while DSM never reads its signal. Remove them."
        )
    return None


def _build_rules(config: Any, kwargs: dict[str, Any]) -> str | None:
    del config
    untrained = [key for key in _UNTRAINED_MODULE_KNOBS if kwargs.get(key)]
    if untrained:
        return (
            f"model_kwargs {untrained} build a parameterised module after the backbone, which "
            "the DSM objective never trains. Remove them."
        )
    return None


def _training_rules(config: Any, kwargs: dict[str, Any]) -> str | None:
    del kwargs
    training = config.training
    declared = sorted(
        f"training.{name}" for name in _declared_training_fields(training) & _COLD_LOSS_PATH_FIELDS
    )
    if training.diffusion is not None:
        declared += sorted(
            f"training.diffusion.{name}"
            for name in _declared_training_fields(training.diffusion) & _COLD_LOSS_PATH_FIELDS
        )
    if declared:
        return (
            f"{declared} are read only by the cold loss path, which the score-prior engine "
            "bypasses. Remove them."
        )
    return None


def declared_sde(config: Any) -> tuple[str | None, float | None, float | None]:
    """The SDE ``model.model_kwargs`` declares for a score generator; raise if it is illegal."""
    model = getattr(config, "model", None)
    if str(getattr(model, "model_type", "") or "").lower() not in SCORE_SDE_MODEL_TYPES:
        return None, None, None
    kwargs = getattr(model, "model_kwargs", None) or {}
    try:
        return resolve_sde(kwargs.get("sde_type"), kwargs.get("sigma_min"), kwargs.get("sigma_max"))
    except ValueError as exc:
        raise ConfigurationError(f"model.model_kwargs: {exc}") from exc


def validate_score_sde_config(config: Any) -> None:
    """Raise ``ConfigurationError`` on any config the score-SDE engine cannot run."""
    physics = getattr(config, "physics", None)
    dc = getattr(physics, "data_consistency", None) if physics else None
    if dc is None or not dc.enabled:
        raise ConfigurationError("sde_type needs physics.data_consistency enabled with a sampler.")
    if not SamplerRegistry.is_registered(dc.method):
        raise ConfigurationError(
            f"physics.data_consistency.method={dc.method!r} is not a registered sampler "
            "(for a VE-SDE arm: 'pc_sampler_consistency')."
        )
    if getattr(config.data, "image_undersampling", False):
        raise ConfigurationError(
            "The score-SDE path builds its own measurement from the delivered image; "
            "data.image_undersampling would mask an already-aliased magnitude a second time."
        )
    us = getattr(config, "undersampling", None)
    if us is None or len(us.mask_types) != 1:
        raise ConfigurationError(
            "The score-SDE path needs an undersampling block with exactly one mask_types entry."
        )
    if dc.eval_noise_level != 0.0 or dc.interval != 1:
        raise ConfigurationError(
            "pc_sampler_consistency applies noise-free DC at every update; "
            "physics.data_consistency.eval_noise_level/interval are not read by it."
        )
    line_axis(config)


#: The two directions a score-SDE line mask is drawn along (raw ``y``/``x`` are refused).
_SDE_DIRECTIONS = frozenset({"phase", "readout"})


def line_axis(config: Any) -> int:
    """Axis the sampled lines run along: the phase-encode axis, or the other one for 'readout'."""
    # Deferred: kspace_process imports the training package, which imports this module.
    from spectramr.models.diffusion.kspace_process import SamplingSurfaces

    acquisition = getattr(config.data, "acquisition", None)
    pe_axis = int(getattr(acquisition, "phase_encode_axis", -2) or -2)
    direction = SamplingSurfaces.read(config.undersampling, None).resolve("mask_direction")
    if (direction or "phase") not in _SDE_DIRECTIONS:
        raise ConfigurationError(
            f"undersampling.mask_direction={direction!r}: the score-SDE measurement takes "
            "'phase' or 'readout'."
        )
    return LINE_AXIS_DIM[line_axis_for(direction or "phase", pe_axis)]
