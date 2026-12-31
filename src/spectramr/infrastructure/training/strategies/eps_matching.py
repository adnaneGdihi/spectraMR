"""Denoising score matching on an image diffusion: the schedule, the noising and the objective."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import ClassVar

import torch

from spectramr.infrastructure.training.step_io import TrainingStepInput

from .engine import LossTerm, PreparedInputs
from .engine.inline_objective import InlineObjectiveMixin, mapping_batch
from .listed_loss_build import pair_term


def make_alphas_cumprod(
    timesteps: int,
    kind: str = "cosine",
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return ``alphas_cumprod`` of length ``timesteps`` (monotone decreasing in t)."""
    if kind == "cosine":
        s = 0.008
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps, device=device, dtype=dtype)
        acp = torch.cos(((x / timesteps + s) / (1.0 + s)) * math.pi * 0.5) ** 2
        acp = acp / acp[0].clamp_min(1e-12)
        return acp[:timesteps].clamp(1e-5, 1.0)
    if kind == "linear":
        # 1000-step linear betas rescaled by 1000/T (IDDPM), so a small T still noises x_T to
        # the pure noise DDIM starts from. Clamped to keep 1-beta in (0, 1].
        scale = 1000.0 / float(timesteps)
        betas = torch.linspace(1e-4, 2e-2, timesteps, device=device, dtype=dtype) * scale
        betas = betas.clamp(1e-4, 0.999)
        return torch.cumprod(1.0 - betas, dim=0).clamp(1e-5, 1.0)
    raise ValueError(f"Unknown beta schedule {kind!r}; expected 'cosine' or 'linear'.")


def q_sample(
    x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor, alphas_cumprod: torch.Tensor
) -> torch.Tensor:
    """Forward diffusion: ``x_t = sqrt(acp_t)·x0 + sqrt(1-acp_t)·noise``."""
    a = alphas_cumprod[t].reshape(-1, 1, 1, 1)
    return a.sqrt() * x0 + (1.0 - a).sqrt() * noise


def noised(
    x0: torch.Tensor, alphas_cumprod: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(x_t, t, noise)`` at one uniform timestep per sample; ``t`` is drawn before the noise."""
    t = torch.randint(0, alphas_cumprod.shape[0], (x0.shape[0],), device=x0.device)
    noise = torch.randn_like(x0)
    return q_sample(x0, t, noise, alphas_cumprod), t, noise


class EpsMatchingObjectiveMixin(InlineObjectiveMixin):
    """DDPM eps-matching on the high-field target: the prior's whole training objective.

    The host implements ``_alphas_cumprod(device, dtype)``.
    """

    reads_raw_batch_target = True

    required_losses: ClassVar[Mapping[str, str]] = {
        "eps_matching": "image_losses",
    }
    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset({"eps_matching"})

    def _alphas_cumprod(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        raise NotImplementedError

    def _own_terms(self) -> tuple[LossTerm, ...]:
        return (pair_term(self, "loss_eps", "eps_matching"),)

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        """The noised target ``x_t``; the drawn noise is what the net is graded on."""
        batch = mapping_batch(self, step)
        x0 = batch["target"]
        acp = self._alphas_cumprod(x0.device, x0.dtype)
        x_t, t, noise = noised(x0, acp)
        return PreparedInputs(
            model_input=x_t,
            # No SOURCE conditioning. contrast_id is not leakage: it picks which contrast the
            # prior synthesizes, and the score net raises if it needs one and gets none.
            forward_kwargs={
                "timesteps": t,
                "field_strength": batch["field_strength_target"],
                "contrast_id": batch.get("contrast_id"),
            },
            batch_context={"target": noise},
        )
