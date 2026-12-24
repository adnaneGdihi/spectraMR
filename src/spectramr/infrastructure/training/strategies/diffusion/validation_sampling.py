"""Validation sampling-step resolution and chunked sampling of DiffusionTrainingStrategy."""

import inspect
import logging
from typing import Any

import torch

from spectramr.core.metrics.scalar_transfer import fuse_to_host
from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.training.sampler_sweep import SweepFacts, swept_steps
from spectramr.infrastructure.training.strategies.diffusion.validation_keys import (
    _POSTERIOR_RECON_SAMPLERS,
    _SAMPLER_STEP_PARAM_NAMES,
)
from spectramr.infrastructure.training.strategies.mixins.utils import masked_measurement
from spectramr.infrastructure.training.strategies.score_sde_engine import ScoreSDEEngine
from spectramr.models.diffusion.reverse_path import resolve_reverse_steps, sample_reverse_path


def _apply_masking_and_verify(
    self,
    input_batch: torch.Tensor,
    mask: torch.Tensor,
    *,
    verify: bool = True,
) -> torch.Tensor:
    """Apply masking to input and verify coverage.

    ``verify=False`` skips the coverage diagnostic (INFO/WARNING logging
    only), which costs a fused device->host transfer; validation passes it
    for every batch after the first.

    Handles:
    - Element-wise masking
    - Data leakage detection
    - Coverage verification
    - Logging of masking effect

    Returns: masked_input tensor
    """
    masked_input = masked_measurement(input_batch, mask)

    # Verification: Check if masking had significant effect (same-channel inputs only; a
    # channel-tiled input has no like-for-like tensor to compare against).
    if (
        verify
        and masked_input.shape == input_batch.shape
        and self.logging_service.logger.isEnabledFor(logging.INFO)
    ):
        in_abs, masked_abs = input_batch.abs().mean(), masked_input.abs().mean()
        diff, input_mean, masked_mean, coverage = fuse_to_host(
            [(masked_input - input_batch).abs().sum(), in_abs, masked_abs, mask.mean()]
        )
        if diff < 1e-6:
            if coverage > 0.999:
                self.logging_service.log_info(
                    "[MASKING-EFFECT] Mask is fully sampled (100% coverage). No leakage warning needed."
                )
            else:
                self.logging_service.log_warning(
                    "[LEAKAGE CHECK] masked_input == input_batch! "
                    f"Mask coverage: {coverage:.2%}. "
                    "Input may already be masked!"
                )
        else:
            reduction = (input_mean - masked_mean) / input_mean if input_mean > 0 else 0
            self.logging_service.log_info(
                f"[MASKING-EFFECT] Input mean: {input_mean:.4f} → Masked mean: {masked_mean:.4f} | "
                f"Reduction: {reduction:.1%} (expected: {1 - coverage:.1%})"
            )

    return masked_input


def _resolve_validation_sampling_steps(self) -> int | None:
    """Resolve the reverse-diffusion step count to use at validation.

    WS1-core-04. Precedence (per ``ValidationConfigSchema.sampler_steps``
    docs): ``validation.sampler_steps`` → ``training.diffusion.
    sampling_steps`` → ``None``. ``None`` means "leave it to the sampler's
    own default", so an arm that configures neither knob is unaffected — and
    the value is only ever forwarded to a sampler whose signature accepts a
    step-count parameter (see ``_generate_validation_prediction``). A
    ``validation.sampling.sweep`` point in force wins over both.
    """
    swept = swept_steps(self)
    if swept is not None:
        return swept
    return declared_reverse_steps(self.config, getattr(self, "num_timesteps", None))


def declared_reverse_steps(config: Any, num_timesteps: int | None) -> int | None:
    """The declared reverse step count: ``validation.sampling.steps``, then the diffusion one."""
    val = config.validation
    val_steps = val.sampling.steps if val is not None else None
    diff_steps = None
    if val_steps is None:
        diff = config.training.diffusion
        diff_steps = getattr(diff, "sampling_steps", None) if diff is not None else None
    return resolve_reverse_steps(val_steps, diff_steps, num_timesteps)


def sampler_sweep_facts(self) -> SweepFacts:
    """Which validation sampler reads a swept step count; mirrors the branches of
    ``_generate_validation_prediction`` (an override of it publishes no consumer)."""
    from spectramr.infrastructure.training.strategies.diffusion.strategy import (
        DiffusionTrainingStrategy,
    )

    gen = unwrap_model(self.generator_model)
    horizon = int(getattr(self, "num_timesteps", 0) or 0) or None
    max_nfe = horizon
    consumer: str | None = None
    deterministic = True  # the non-cold branches pin their draws per batch
    overridden = (
        type(self)._generate_validation_prediction
        is not DiffusionTrainingStrategy._generate_validation_prediction
    )
    engine = getattr(self, "_score_sde", None)
    if overridden or (isinstance(engine, ScoreSDEEngine) and engine.owns_validation):
        consumer = None
    elif self._is_cold_diffusion():
        val = self.config.validation
        if val is not None and val.sampling.enable_multistep_cold and hasattr(gen, "sample"):
            consumer = "cold_reverse_path"
        sigma = float(getattr(gen, "sampler_sigma", 0.0) or 0.0)
        deterministic = sigma == 0.0 or getattr(gen, "sampler_seed", None) is not None
    elif self._is_latent_diffusion():
        if hasattr(gen, "sample"):
            params = inspect.signature(gen.sample).parameters
            consumer = next((n for n in _SAMPLER_STEP_PARAM_NAMES if n in params), None)
    elif self._pixel_epsilon is True:
        consumer = "pixel_epsilon_ddim"
        # steps >= horizon switches to the ancestral DDPM step, a different sampler.
        max_nfe = None if horizon is None else horizon - 1
    else:
        diff = self.config.training.diffusion if self.config.training is not None else None
        sampler = str(getattr(diff, "inference_sampler", "") or "").lower()
        posterior = sampler in _POSTERIOR_RECON_SAMPLERS and hasattr(gen, "sample")
        if not posterior and hasattr(gen, "multistep_inference"):
            consumer = "multistep_inference"
    return SweepFacts(step_consumer=consumer, deterministic=deterministic, max_nfe=max_nfe)


def _consistency_validation_steps(self) -> int:
    """Steps of a consistency model's validation sampler (``multistep_inference``).

    A DECLARED count wins, through :meth:`_resolve_validation_sampling_steps`;
    ``training.diffusion.sampling_steps`` has a schema default of 100, so it
    counts only when the arm wrote it. Undeclared keeps the historical 2.
    """
    swept = swept_steps(self)
    if swept is not None:
        return swept
    val = self.config.validation
    diff = self.config.training.diffusion
    declared = (val is not None and val.sampling.steps is not None) or (
        diff is not None and "sampling_steps" in diff.model_fields_set
    )
    steps = self._resolve_validation_sampling_steps() if declared else None
    return 2 if steps is None else int(steps)


def _sample_multistep_chunked(
    self,
    gen: Any,
    measurement: torch.Tensor,
    mask: torch.Tensor | None,
    steps: int | None,
    smaps: torch.Tensor | None = None,
    start_timestep: int | None = None,
    seed_offset: int = 0,
    contrast_idx: torch.Tensor | None = None,
    reference: torch.Tensor | None = None,
    measured_lines: torch.Tensor | None = None,
    measurement_noise_sigma: torch.Tensor | None = None,
) -> torch.Tensor:
    """Validation's call into the one reverse path, at ``validation.loader.chunk_size``.

    :func:`~spectramr.models.diffusion.reverse_path.sample_reverse_path`
    owns the chunk loop, and predict calls it with the same chunk size, so
    this reconstruction is the one ``spectramr predict`` returns (#2067).
    Chunking caps peak memory at one chunk's activations: the multi-step
    path once ran the whole batch and OOM'd every experiment_11 validation
    (2026-06-14).
    """
    return sample_reverse_path(
        gen,
        measurement,
        mask=mask,
        steps=steps,
        chunk_size=self.config.validation.loader.chunk_size,
        smaps=smaps,
        start_timestep=start_timestep,
        seed_offset=seed_offset,
        contrast_idx=contrast_idx,
        reference=reference,
        measured_lines=measured_lines,
        measurement_noise_sigma=measurement_noise_sigma,
    )
