"""Prediction-type resolution and cold/latent queries of DiffusionTrainingStrategy."""

from collections.abc import Callable
from typing import Any

import torch
from pydantic import BaseModel

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.schedulers.pixel_reverse_chain import sample_pixel_chain
from spectramr.infrastructure.training.strategies.diffusion.input_guidance import (
    chain_start,
    forward_noise_law,
    guidance_weight,
)
from spectramr.models.diffusion.reverse_path import takes_coil_maps


def applies_data_consistency_itself(self, generator: Any) -> bool:
    """A VE-SDE generator is sampled by the score-SDE engine, which runs the declared DC."""
    return isinstance(getattr(generator, "sde_type", None), str)


def declared_prediction_type(diffusion: Any) -> str | None:
    """The explicit ``training.diffusion.prediction_type``, or ``None`` when undeclared.

    The schema default is ``epsilon``, which the pixel path never trained, so
    reading the default would retarget every undeclared pixel arm. Only an
    explicit declaration counts; a schema without field tracking counts as declared.
    """
    fields_set = getattr(diffusion, "model_fields_set", None)
    if fields_set is not None and "prediction_type" not in fields_set:
        return None
    declared = diffusion.prediction_type
    return str(getattr(declared, "value", declared)).lower()


def samples_through_pixel_chain(generator: Any) -> bool:
    """Whether ``generator`` (instance or class) has no ``generate`` that inverts x0 training."""
    return bool(getattr(generator, "needs_pixel_chain", False))


def _declared_prediction_type(self) -> str | None:
    """:func:`declared_prediction_type` of this run's ``training.diffusion``."""
    return declared_prediction_type(self.config.training.diffusion)


def _validate_prediction_type(self) -> None:
    """Raise when ``training.diffusion.prediction_type`` is not what runs.

    ``v_prediction`` is never implemented here. Latent diffusion trains epsilon.
    On the pixel path an explicit ``epsilon`` selects ε-prediction (see
    ``_pixel_epsilon``); an explicit ``epsilon`` on a masking (cold) forward
    process has no noise target and raises.
    """
    declared = self._declared_prediction_type()
    self._pixel_epsilon = False
    reads = getattr(self, "reads_parameterization", False)
    diffusion = self.config.training.diffusion
    extra = (diffusion.model_extra or {}) if isinstance(diffusion, BaseModel) else {}
    if "parameterization" in extra and not reads:
        raise ConfigurationError(
            f"training.diffusion.parameterization={extra['parameterization']!r} is not read by "
            f"{type(self).__name__}; the objective is training.diffusion.prediction_type "
            "('epsilon' or 'sample')."
        )
    step = getattr(diffusion, "denoise_from_timestep", None)
    if isinstance(step, int) and (
        self._is_latent_diffusion()
        or self._is_cold_diffusion()
        or not (declared == "epsilon" or samples_through_pixel_chain(self.generator_model))
    ):
        raise ConfigurationError(
            f"training.diffusion.denoise_from_timestep={step} is read by the pixel reverse chain "
            f"only, and model_type={self.config.model.model_type!r} does not validate through it."
        )
    if declared == "v_prediction":
        raise ConfigurationError(
            "training.diffusion.prediction_type='v_prediction' is not implemented on "
            "DiffusionTrainingStrategy. Declare 'epsilon' or 'sample'."
        )
    if self._is_latent_diffusion():
        if declared not in (None, "epsilon"):
            raise ConfigurationError(
                f"training.diffusion.prediction_type={declared!r} is not the objective this "
                f"run would optimise. model_type={self.config.model.model_type!r} resolves to "
                "the latent-space path, whose loss target is the injected latent noise, "
                "i.e. 'epsilon'-prediction. Declare prediction_type: epsilon or move the arm "
                "to a strategy that implements the objective you want."
            )
        return
    if declared != "epsilon":
        return
    if self._is_cold_diffusion():
        raise ConfigurationError(
            f"training.diffusion.prediction_type='epsilon' is declared for "
            f"model_type={self.config.model.model_type!r}, whose forward process is a "
            "masking/degradation (cold diffusion). It injects no Gaussian noise, so there is "
            "no epsilon target. Remove the declaration, or move the arm to a Gaussian "
            "pixel-space model."
        )
    if takes_coil_maps(self.config.model.model_type):
        raise ConfigurationError(
            f"training.diffusion.prediction_type='epsilon' is not implemented for "
            f"coil-map model_type={self.config.model.model_type!r}."
        )
    self._pixel_epsilon = True


def _sample_pixel_epsilon(
    self,
    cond_input: torch.Tensor,
    gen_kwargs: dict[str, Any],
    shape: torch.Size,
    forward_chunked: Callable[..., Any],
    project: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
    x0_prediction: bool = False,
) -> torch.Tensor:
    """Reverse-sample a pixel ε-prediction arm; the network's ε drives the posterior.

    ``x0_prediction`` reads the network output as the clean image (``sample`` objective)
    and converts it to the ε the same posterior steps consume.

    A full-length chain (``validation.sampling.steps`` absent or >= T) takes the
    ancestral DDPM step ``DiffusionScheduler.denoise_step``. A shorter chain takes
    deterministic DDIM hops over a strided schedule. Both are the scheduler that
    training uses. ``project(x, t_prev)``, when given, runs after every step
    (``t_prev = -1`` after the last), e.g. data consistency. Returns the sample at t = 0.
    """
    weight = guidance_weight(self.config.training.diffusion)

    def forward(x: torch.Tensor, t_vec: torch.Tensor, condition: torch.Tensor) -> Any:
        x_in = self._maybe_condition_on_input(
            x,
            input_batch=condition,
            noisy_images=x,
            is_cold_diffusion=False,
            is_latent_diffusion=False,
        )
        return forward_chunked(x_in, t_vec, False, gen_kwargs)

    def predict(x: torch.Tensor, t_vec: torch.Tensor) -> Any:
        conditional = forward(x, t_vec, cond_input)
        if weight == 1.0:
            return conditional
        free = forward(x, t_vec, torch.zeros_like(cond_input))
        return free + weight * (conditional - free)

    return sample_pixel_chain(
        self.scheduler,
        horizon=int(self.num_timesteps),
        steps=self._resolve_validation_sampling_steps(),
        shape=shape,
        predict=predict,
        x0_prediction=x0_prediction,
        project=project,
        start=chain_start(self, cond_input),
        noise_law=forward_noise_law(self.generator_model),
    )


def _is_latent_diffusion(self) -> bool:
    """Check if current model is a latent diffusion model.

    Routes ALL LDM variants to the latent-space q_sample / loss path.
    The previous substring-only check (``"latent_diffusion" in model_type``)
    silently failed for ``latent_gaussian_diffusion`` because the shared
    ``"gaussian_"`` token breaks the substring (``"latent_gaussian_diffusion"``
    does **not** contain ``"latent_diffusion"`` as a contiguous substring).
    That regressed exp 32b with the May 2026
    ``hr_fakes [2,1,32,32] vs target [2,1,256,256]`` shape mismatch — the
    strategy ran the LDM through pixel-space diffusion, the model's
    internal ``encode_to_latent`` shrank the prediction to 32×32, and the
    loss compared against the un-encoded 256×256 target.
    """  # noqa: RUF002
    return is_latent_model_type(str(self.config.model.model_type))


def is_latent_model_type(model_type: str) -> bool:
    """Whether ``model_type`` names a latent diffusion model; see :func:`_is_latent_diffusion`."""
    mt = model_type.lower()
    # Explicit list — matches the registry-dispatcher pattern (CLAUDE.md).
    ldm_types = {
        "latent_diffusion",
        "latent_gaussian_diffusion",
        "ldm",
    }
    if mt in ldm_types:
        return True
    # Fallback: any model_type that names BOTH "latent" and "diffusion"
    # (catches future LDM variants like ``latent_cold_diffusion``).
    return ("latent" in mt) and ("diffusion" in mt)


def _cold_degradation_source(self) -> str:
    """Which tensor the cold forward process degrades: ``input`` or ``target``.

    Reads ``training.diffusion.degradation_source`` (validated by the schema,
    default ``input``). Stamped into provenance so a run records which
    supervision regime it actually used (issue #536).
    """
    # Guarded DIRECT access, not getattr-fallback: the schema declares
    # ``training.diffusion`` (``| None``) and ``degradation_source`` (with a
    # default), so a getattr here would only mask a schema regression — which
    # is exactly what test_diffusion_reads_config_directly pins on this file.
    diffusion = self.config.training.diffusion
    source = "input" if diffusion is None else diffusion.degradation_source
    if source not in ("input", "target"):
        raise ConfigurationError(
            f"training.diffusion.degradation_source must be 'input' or 'target', got {source!r}."
        )
    return source


def _min_meaningful_timestep(self) -> int:
    """Lowest timestep worth training on, taken from the degradation operator.

    Delegates to ``KSpaceUndersamplingProcess.min_meaningful_timestep`` (the
    SSOT) so the training sampler and the reverse schedule agree by
    construction: the reverse loop's final, decisive step runs at this
    timestep, and training must cover it (issue #535).

    Falls back to 1 for non-cold paradigms and for generators exposing no
    ``kspace_process`` — for Gaussian diffusion t=0 genuinely is the clean
    sample and excluding it is correct.
    """
    if not self._is_cold_diffusion():
        return 1
    gen = (
        self.generator_model.module
        if hasattr(self.generator_model, "module")
        else self.generator_model
    )
    process = getattr(gen, "kspace_process", None)
    floor = getattr(process, "min_meaningful_timestep", None)
    if floor is None:
        return 1
    return int(floor())
