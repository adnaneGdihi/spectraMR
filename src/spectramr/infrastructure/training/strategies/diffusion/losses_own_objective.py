"""Training-loss stage of the generators that own their forward process and regression pair."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.strategies.diffusion.input_guidance import (
    drop_condition,
    guidance_weight,
)


def owns_objective(generator: Any) -> bool:
    """Whether ``generator.objective_pair`` replaces the Gaussian noising of the target."""
    return getattr(unwrap_model(generator), "owns_training_objective", False) is True


def input_condition(self, generator: Any, input_batch: torch.Tensor) -> torch.Tensor | None:
    """The measured image when the arm declares it, checked against the network's width."""
    declared, built = self._conditions_on_input(), generator.condition_channels
    if declared != (built > 0):
        raise ConfigurationError(
            f"training.diffusion.condition_on_input={declared}, but model.in_channels leaves "
            f"{built} channel(s) for the condition; declare both or neither."
        )
    if guidance_weight(self.config.training.diffusion) != 1.0:
        raise ConfigurationError(
            f"training.diffusion.guidance_scale is not applied by {type(generator).__name__}'s "
            "own sampler; remove it."
        )
    return drop_condition(self, input_batch) if declared else None


def own_objective_pass(self, ctx: Any) -> None:
    """Fill ``ctx`` with the pair the declared image losses compare."""
    module = unwrap_model(self.generator_model)
    condition = input_condition(self, module, ctx.input_batch)
    # The wrapper is passed in, so a distributed backend sees the forward it reduces.
    pair = module.objective_pair(self.generator_model, ctx.target_batch, condition)
    self._declare_model_input(
        {"model_input": pair.model_input, "target": ctx.target_batch},
        in_kspace_keys=set(),
        extra={"model_input_key": "model_input", "note": type(module).__name__},
    )
    ctx.batch_data = ctx.kwargs.get("batch_data")
    ctx.current_step = ctx.kwargs.get("iteration", 0)
    ctx.is_cold_diffusion = ctx.is_latent_diffusion = False
    ctx.model_input = ctx.noisy_images = pair.model_input
    ctx.hr_fakes_for_loss = ctx.predicted_output = pair.prediction
    ctx.target_for_loss = pair.target
    ctx.timesteps = pair.timesteps
    ctx.train_pair_is_image = pair.is_image
