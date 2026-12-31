"""Which diffusion arms ``spectramr infer`` serves, and the sampling facts it must mirror.

``infer`` serves an arm only where training's validation pass defines the procedure:
the pixel reverse chain of :func:`~spectramr.infrastructure.training.schedulers.
pixel_reverse_chain.sample_pixel_chain` conditioned on the loader's input. Every other
validation branch is refused here, naming the branch, until its owner fixes an infer
convention for it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from spectramr.infrastructure.training.strategies.diffusion.input_guidance import (
    guidance_weight,
)
from spectramr.infrastructure.training.strategies.diffusion.prediction_type import (
    declared_prediction_type,
    is_latent_model_type,
    samples_through_pixel_chain,
)
from spectramr.infrastructure.training.strategies.diffusion.validation_keys import (
    _POSTERIOR_RECON_SAMPLERS,
)
from spectramr.infrastructure.training.strategies.diffusion.validation_sampling import (
    declared_reverse_steps,
)
from spectramr.models.diffusion.reverse_path import takes_coil_maps

#: Methods whose override means a subclass validates through its own sampler.
_VALIDATION_HOOKS = (
    "_generate_validation_prediction",
    "_sample_pixel_epsilon",
    "_maybe_condition_on_input",
    "_forward_through_model",
)

_OWNER_DECISION = (
    "infer mirrors only the conditioned pixel reverse chain, so serving it needs an owner "
    "decision on the infer convention; score it through validation"
)


def _validation_branch(cls: type, config: Any) -> str | None:
    """The validation branch that is not the conditioned pixel chain, or ``None`` when it is."""
    from spectramr.infrastructure.training.strategies.diffusion.strategy import (
        DiffusionTrainingStrategy,
    )
    from spectramr.infrastructure.training.strategies.score_sde_config import is_score_prior_arm
    from spectramr.models.init_registry import populate_model_registry
    from spectramr.models.registry import get_model_class

    overridden = [
        name
        for name in _VALIDATION_HOOKS
        if getattr(cls, name) is not getattr(DiffusionTrainingStrategy, name)
    ]
    if overridden:
        return f"it validates through its own {cls.__name__}.{overridden[0]}"
    if is_score_prior_arm(config) or (config.model.model_kwargs or {}).get("sde_type"):
        return "its validation samples through the score-SDE engine"
    model_type = str(config.model.model_type)
    if is_latent_model_type(model_type):
        return "its validation samples the latent model's own sample(shape)"
    diffusion = config.training.diffusion
    if diffusion is None:
        return "it declares no training.diffusion, which this strategy's training requires"
    populate_model_registry()
    model_class = get_model_class(model_type)
    posterior = str(getattr(diffusion, "inference_sampler", "") or "").lower()
    epsilon = declared_prediction_type(diffusion) == "epsilon" and not takes_coil_maps(model_type)
    posterior_arm = posterior in _POSTERIOR_RECON_SAMPLERS and hasattr(model_class, "sample")
    if posterior_arm or not (epsilon or samples_through_pixel_chain(model_class)):
        return (
            "its validation takes the generic branch (a posterior sampler, multistep_inference, "
            "generate(input) or one noisy forward), not the pixel reverse chain"
        )
    if guidance_weight(diffusion) != 1.0:
        return "its validation combines a conditional and an unconditional prediction"
    if getattr(model_class, "owns_forward_noise", False):
        return "its validation draws the model's own non-Gaussian noise"
    if diffusion.condition_on_input is not True:
        return (
            "its validation samples the pixel chain unconditioned from noise, so the "
            "measurement conditions nothing"
        )
    return None


def standalone_infer_blocker(cls: type, config: Any) -> str | None:
    """Why ``infer`` cannot serve this diffusion arm, or ``None``; cold arms take their own route."""
    if cls.resolve_inference_family(config) != "diffusion":
        return None
    branch = _validation_branch(cls, config)
    return None if branch is None else f"{branch}; {_OWNER_DECISION}"


@dataclass(frozen=True)
class PixelChainRequest:
    """What :func:`sample_pixel_chain` needs from the settings that the dumped config loses."""

    horizon: int
    steps: int | None
    x0_prediction: bool
    out_channels: int


def pixel_chain_request(config: Any) -> PixelChainRequest:
    """The facts training's validation samples with, read from the settings object.

    The sample takes ``model.out_channels``: training draws it in the target's channels and
    raises when the network's output differs, so the two agree for any arm that trained.
    """
    diffusion = config.training.diffusion
    horizon = int(diffusion.timesteps)
    return PixelChainRequest(
        horizon=horizon,
        steps=declared_reverse_steps(config, horizon),
        x0_prediction=declared_prediction_type(diffusion) != "epsilon",
        out_channels=int(config.model.out_channels),
    )


__all__ = [
    "PixelChainRequest",
    "pixel_chain_request",
    "standalone_infer_blocker",
]
