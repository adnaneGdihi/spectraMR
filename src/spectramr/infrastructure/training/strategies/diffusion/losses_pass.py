"""DiffusionLossAssembler: the training loss pass of DiffusionTrainingStrategy."""

from dataclasses import dataclass
from typing import Any

import torch

from spectramr.infrastructure.training.strategies.diffusion.losses_forward import forward_pass
from spectramr.infrastructure.training.strategies.diffusion.losses_own_objective import (
    own_objective_pass,
    owns_objective,
)
from spectramr.infrastructure.training.strategies.diffusion.losses_report import report_and_metrics
from spectramr.infrastructure.training.strategies.diffusion.losses_terms import loss_terms
from spectramr.infrastructure.training.strategies.score_sde_engine import ScoreSDEEngine
from spectramr.infrastructure.training.strategies.score_sde_rung_scored import RungScoredEngine


@dataclass(slots=True)
class LossContext:
    acquired_plane: Any = None
    batch_data: Any = None
    contrast_idx: Any = None
    current_step: Any = None
    diffusion_pair: Any = None
    epoch: Any = None
    hr_fakes_for_loss: Any = None
    input_batch: Any = None
    is_cold_diffusion: Any = None
    is_latent_diffusion: Any = None
    kwargs: Any = None
    mask: Any = None
    model_input: Any = None
    noise: Any = None
    noisy_images: Any = None
    predicted_output: Any = None
    scale: Any = None
    target_batch: Any = None
    target_for_loss: Any = None
    timesteps: Any = None
    train_pair_is_image: bool = True


class DiffusionLossAssembler:
    def __init__(self, host) -> None:
        self.host = host

    def run(
        self, input_batch: torch.Tensor, target_batch: torch.Tensor, epoch: int, **kwargs: Any
    ) -> dict[str, torch.Tensor]:
        return _run(self.host, input_batch, target_batch, epoch, **kwargs)


def _run(
    self, input_batch: torch.Tensor, target_batch: torch.Tensor, epoch: int, **kwargs: Any
) -> dict[str, torch.Tensor]:
    # DEBUG: Log input shapes at function entry
    if isinstance(self._score_sde, (ScoreSDEEngine, RungScoredEngine)):
        return self._score_sde.losses(self, target_batch, kwargs.get("batch_data"))
    ctx = LossContext()
    ctx.epoch = epoch
    ctx.input_batch = input_batch
    ctx.kwargs = kwargs
    ctx.target_batch = target_batch
    if owns_objective(self.generator_model):
        own_objective_pass(self, ctx)
    else:
        forward_pass(self, ctx)

    ctx.epoch = epoch
    ctx.target_batch = target_batch
    loss_terms(self, ctx)

    ctx.input_batch = input_batch
    report_and_metrics(self, ctx)

    return self._loss_dict_reuse
