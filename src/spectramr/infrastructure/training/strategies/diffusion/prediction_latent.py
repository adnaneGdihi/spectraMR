"""Latent and default arms of the validation prediction pass."""

import inspect

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.training.schedulers.pixel_reverse_chain import sample_pixel_chain
from spectramr.infrastructure.training.strategies.diffusion.losses_own_objective import (
    input_condition,
    owns_objective,
)
from spectramr.infrastructure.training.strategies.diffusion.validation_keys import (
    _POSTERIOR_RECON_SAMPLERS,
    _SAMPLER_STEP_PARAM_NAMES,
)


def latent_arm(self, ctx):
    _forward_chunked = ctx._forward_chunked
    gen = ctx.gen
    gen_kwargs = ctx.gen_kwargs
    hr_fakes = ctx.hr_fakes
    steps = ctx.steps
    target_batch = ctx.target_batch
    gen = unwrap_model(self.generator_model)
    if hasattr(gen, "sample"):
        # Use target shape so output matches [B, C, H, W] of target.
        sample_kwargs = {
            k: v for k, v in gen_kwargs.items() if k in ("contrast_idx", "condition_image")
        }
        # WS1-core-04: honor the configured validation sampling-step
        # count. Pass it ONLY under the parameter name this sampler
        # actually exposes (ddim: num_inference_steps; others vary),
        # so a sampler that doesn't accept it keeps its own default —
        # i.e. a strict no-op for arms that set neither knob.
        steps = self._resolve_validation_sampling_steps()
        if steps is not None:
            params = inspect.signature(gen.sample).parameters
            for _name in _SAMPLER_STEP_PARAM_NAMES:
                if _name in params:
                    sample_kwargs[_name] = steps
                    break
            else:
                if getattr(self, "_sampler_sweep_point", None) is not None:
                    raise RuntimeError(
                        f"validation.sampling.sweep: {type(gen).__name__}.sample() "
                        f"exposes none of {_SAMPLER_STEP_PARAM_NAMES}; the swept "
                        "step count cannot reach it."
                    )
                # No matching parameter: the configured step count
                # cannot be honoured. Say so -- silently dropping it
                # is how ldm_ulf_to_hf's `sampler_steps: 25` ran the
                # full 1000-step chain for months (pitfall #15).
                self.logging_service.log_warning(
                    f"validation.sampler_steps={steps} is configured but "
                    f"{type(gen).__name__}.sample() exposes none of "
                    f"{_SAMPLER_STEP_PARAM_NAMES} -- the sampler will run "
                    f"its own default step count, NOT {steps}."
                )
        hr_fakes = gen.sample(
            target_batch.shape,
            device=str(target_batch.device),
            **sample_kwargs,
        )
    else:
        # The network predicts noise, so one forward is not an image: run the training
        # scheduler's reverse chain in the latent space, then decode.
        z0 = sample_pixel_chain(
            self.scheduler,
            horizon=int(self.num_timesteps),
            steps=self._resolve_validation_sampling_steps(),
            shape=gen.encode_to_latent(target_batch).shape,
            predict=lambda z, t: _forward_chunked(z, t, True, gen_kwargs),
            x0_prediction=False,
        )
        hr_fakes = gen.decode_from_latent(z0)
    ctx.gen = gen
    ctx.hr_fakes = hr_fakes


def pixel_arm(self, ctx):
    _forward_chunked = ctx._forward_chunked
    gen_kwargs = ctx.gen_kwargs
    model_input = ctx.model_input
    target_batch = ctx.target_batch
    hr_fakes = self._sample_pixel_epsilon(
        model_input,
        gen_kwargs,
        target_batch.shape,
        _forward_chunked,
        x0_prediction=self._pixel_epsilon is not True,
    )
    ctx.hr_fakes = hr_fakes


def generic_arm(self, ctx):
    _forward_chunked = ctx._forward_chunked
    gen = ctx.gen
    gen_kwargs = ctx.gen_kwargs
    hr_fakes = ctx.hr_fakes
    model_input = ctx.model_input
    noisy_input = ctx.noisy_input
    timestep = ctx.timestep
    gen = unwrap_model(self.generator_model)
    _diffusion_cfg = self.config.training.diffusion if self.config.training is not None else None
    _inf_sampler = str(getattr(_diffusion_cfg, "inference_sampler", "") or "").lower()
    if _inf_sampler in _POSTERIOR_RECON_SAMPLERS and hasattr(gen, "sample"):
        # XC.1: a posterior reconstruction sampler (e.g. dds) is
        # configured — dispatch the CONDITIONED reverse loop through
        # the SamplerRegistry with the measurement, rather than the
        # unconditional ``generate``. This consumes ``inference_sampler:
        # dds`` end-to-end on a score arm (gated on the posterior set,
        # so default score arms keep the ``generate`` path).
        if gen_kwargs.get("kspace_measured") is None or gen_kwargs.get("mask") is None:
            raise ValueError(
                f"inference_sampler={_inf_sampler!r} needs the measurement and mask, but "
                "validation built neither: the input is not k-space (declare "
                "model.input_type: kspace) or undersampling is not declared."
            )
        if hasattr(gen, "network_predicts_x0"):
            gen.network_predicts_x0 = self._pixel_epsilon is not True
        hr_fakes = gen.sample(
            measurement=gen_kwargs["kspace_measured"],
            mask=gen_kwargs["mask"],
        )
    elif hasattr(gen, "multistep_inference"):
        # Consistency model: the declared step count, else the paper's 2.
        # It starts from noise; the input enters only as the declared condition.
        hr_fakes = gen.multistep_inference(
            torch.randn_like(ctx.target_batch),
            steps=self._consistency_validation_steps(),
            condition=input_condition(self, gen, model_input),
        )
    elif hasattr(gen, "generate"):
        # Score-based diffusion: ``generate`` runs the full
        # reverse SDE (p_sample_loop) and returns a clean image.
        if owns_objective(gen):
            hr_fakes = gen.generate(
                model_input,
                steps=self._resolve_validation_sampling_steps(),
                condition=input_condition(self, gen, model_input),
            )
        else:
            hr_fakes = gen.generate(model_input)
    else:
        # Legacy single-step forward path (kept for backward
        # compatibility with non-diffusion generators that route
        # through DiffusionTrainingStrategy).
        noisy_input = self.q_sample(model_input, timestep, torch.randn_like(model_input))
        hr_fakes = _forward_chunked(noisy_input, timestep, self._is_latent_diffusion(), gen_kwargs)
    ctx.hr_fakes = hr_fakes
