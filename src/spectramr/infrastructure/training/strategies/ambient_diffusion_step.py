"""Step bodies of :class:`AmbientDiffusionStrategy`.

The functions take the strategy as ``self`` and are called by the class's methods.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from spectramr.infrastructure.physics.multicoil_ei_operator import interleaved_to_complex
from spectramr.infrastructure.training.strategies.ambient_measurement import declare_ambient_input
from spectramr.infrastructure.training.strategies.engine import (
    LossTerm,
    Prediction,
    PreparedInputs,
    StepContext,
)
from spectramr.infrastructure.training.strategies.engine.terms import Term, graded_loss
from spectramr.models.losses.ambient_consistency_loss import ambient_consistency_residual


def ambient_diffusion_step(
    model_eps: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    predict_x0: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    q_sample: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    x_start: torch.Tensor,
    t: torch.Tensor,
    noise: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Run one diffusion step and recover the clean-image estimate.

    Args:
        model_eps: ``(x_t, t) -> eps_pred`` (the score/eps network).
        predict_x0: ``(x_t, t, eps) -> x0`` (the schedule's eps→x₀ map).
        q_sample: ``(x_start, t, noise) -> x_t`` (forward diffusion).
        x_start: the Λ zero-filled surrogate clean image.
        t: diffusion timesteps.
        noise: the Gaussian noise injected by ``q_sample``.

    Returns:
        ``(eps_pred, x0_pred, x_t)``. ``x_t`` is returned rather than discarded
        because it is the tensor the network is fed, and the caller owes it to
        the debug-snapshot contract (non-negotiable 14): the strategy's
        ``first_steps/input_prepared`` is captured before any of this runs.
        Recomputing ``q_sample`` at the call site to recover it would duplicate
        work in the training loop for no reason (non-negotiable 9).
    """
    x_t = q_sample(x_start, t, noise)
    eps_pred = model_eps(x_t, t)
    x0_pred = predict_x0(x_t, t, eps_pred)
    return eps_pred, x0_pred, x_t


def own_terms(self: Any) -> tuple[LossTerm, ...]:
    """Noise-prediction MSE plus the held-out k-space consistency of the x0 estimate."""

    def consistency(ctx: StepContext) -> torch.Tensor:
        held = ctx.prepared.batch_context
        x0_pred = ctx.prediction.intermediates[0]
        coil_x0 = held["maps"] * interleaved_to_complex(x0_pred)
        return ambient_consistency_residual(
            coil_x0, held["y"], held["theta"], weight=self.ambient_weight
        )

    return (
        Term("loss_diffusion_denoise", graded_loss("l2"), self.denoise_weight),
        Term("loss_ambient_consistency", consistency, 1.0),
    )


def step_prediction(self: Any, prepared: PreparedInputs) -> Prediction:
    """One diffusion step; the x0 estimate travels as an intermediate."""
    held = prepared.batch_context
    gen, x_start = held["gen"], prepared.model_input
    eps_pred, x0_pred, x_t = ambient_diffusion_step(
        gen._model_forward,
        gen._predict_start_from_noise,
        gen.q_sample,
        x_start,
        held["t"],
        held["target"],
    )
    if held["declare"]:
        declare_ambient_input(self, x_t, x_start, held["acquired"])
    return Prediction(eps_pred, intermediates=[x0_pred])
