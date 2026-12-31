"""Condition dropout, guidance, noise law and starting state of the pixel diffusion chain.

``training.diffusion.cond_drop_prob`` and ``guidance_scale`` carry schema defaults that never
ran, so each counts only when the arm declares it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.domain.exceptions import ConfigurationError


def _declared(diffusion: Any, name: str) -> float | None:
    fields_set = getattr(diffusion, "model_fields_set", None)
    if fields_set is None or name not in fields_set:
        return None
    value = getattr(diffusion, name)
    return None if value is None else float(value)


def condition_drop_prob(diffusion: Any) -> float:
    """The declared per-sample probability of training without the condition."""
    prob = _declared(diffusion, "cond_drop_prob") or 0.0
    if not 0.0 <= prob < 1.0:
        raise ConfigurationError(f"training.diffusion.cond_drop_prob={prob} is not in [0, 1).")
    return prob


def guidance_weight(diffusion: Any) -> float:
    """The guidance scale the conditioned chain runs with; 1.0 is the plain conditional chain."""
    if getattr(diffusion, "condition_on_input", False) is not True:
        return 1.0
    weight = _declared(diffusion, "guidance_scale")
    weight = 1.0 if weight is None else weight
    if weight != 1.0 and condition_drop_prob(diffusion) == 0.0:
        raise ConfigurationError(
            f"training.diffusion.guidance_scale={weight} extrapolates from an unconditional "
            "prediction that cond_drop_prob=0 never trains; declare cond_drop_prob > 0."
        )
    return weight


def drop_condition(self, condition: torch.Tensor) -> torch.Tensor:
    """``condition`` zeroed for the training samples drawn at ``cond_drop_prob``."""
    if not self._conditions_on_input():
        return condition
    prob = condition_drop_prob(self.config.training.diffusion)
    if prob == 0.0:
        return condition
    keep = torch.rand(condition.shape[0], device=condition.device) >= prob
    return condition * keep.view(-1, *([1] * (condition.dim() - 1))).to(condition.dtype)


def chain_start(self, measured: torch.Tensor) -> tuple[torch.Tensor, int] | None:
    """The measured image and the step the chain starts from it at, or ``None`` for pure noise.

    An unconditional prior sees the measurement through this start alone (SDEdit, Meng et al.,
    ICLR 2022): the image noised to that step, then denoised by the reverse chain.
    """
    diffusion = self.config.training.diffusion
    step = getattr(diffusion, "denoise_from_timestep", None)
    if not isinstance(step, int):
        return None
    if self._conditions_on_input() or step >= int(self.num_timesteps):
        raise ConfigurationError(
            f"training.diffusion.denoise_from_timestep={step} needs an unconditional arm and a "
            f"step below timesteps={self.num_timesteps}."
        )
    return measured, step


def forward_noise_law(generator: Any) -> Callable[..., torch.Tensor] | None:
    """The generator's own standardised noise ``law(like, t)``, or ``None`` for Gaussian noise."""
    inner = unwrap_model(generator)
    if getattr(inner, "owns_forward_noise", False) is not True:
        return None
    return inner.diffusion.forward_noise
