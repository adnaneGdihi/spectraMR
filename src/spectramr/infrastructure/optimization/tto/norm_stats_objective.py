r"""``norm_stats_adapt``: the weight objective that re-estimates running statistics and trains nothing.

AdaBN-style baseline for an adaptation study: the cumulative mean and variance of every
running-statistic norm are recomputed over the target-domain batches the strategy sees
(``momentum=None``, one reset on the first batch), and no weight moves. Only those norms are in
train mode during the forward, so dropout stays off. ``SpectraTestTimeAdaptationStrategy`` reads
``updates_weights`` and takes no optimizer step for this objective.
"""

from collections.abc import Callable, Mapping
from typing import ClassVar

import torch
from torch import nn

from spectramr.config.schemas.training.spectra_tta import SpectraTTAConfig
from spectramr.infrastructure.optimization.norm_statistics import (
    NormStatisticsNotApplicableError,
    NormStatReport,
    running_stat_modules,
)
from spectramr.infrastructure.optimization.tto.objectives import register_tto_objective
from spectramr.models.losses.kspace_consistency_tta_loss import KspaceConsistencyTTALoss

__all__ = ["NormStatsAdaptObjective"]


@register_tto_objective("norm_stats_adapt", kind="weights")
class NormStatsAdaptObjective:
    """Running-statistic recompute; the returned scalar is the k-space consistency, for monitoring."""

    loss_key: ClassVar[str] = "norm_stats_adapt"
    required_loss: ClassVar[str | None] = None
    needs_image_input: ClassVar[bool] = False
    needs_step_budget: ClassVar[bool] = True
    holdout_validation: ClassVar[bool] = False
    updates_weights: ClassVar[bool] = False

    def __init__(self, config: SpectraTTAConfig, consistency: KspaceConsistencyTTALoss) -> None:
        self._consistency = consistency
        self._started = False
        self._n_modules = 0
        self._n_batches = 0

    def require_applicable(self, model: nn.Module) -> None:
        """Raise ``NormStatisticsNotApplicableError`` for a model with no running-statistic norm."""
        if not running_stat_modules(model):
            raise NormStatisticsNotApplicableError(
                "norm_stats_adapt needs a BatchNorm-family layer that tracks running statistics; "
                "this model has none (InstanceNorm and GroupNorm keep no running statistics).",
                NormStatReport(applicable=False, n_modules=0, n_batches=0),
            )

    def report(self) -> NormStatReport:
        return NormStatReport(
            applicable=self._n_modules > 0, n_modules=self._n_modules, n_batches=self._n_batches
        )

    def loss(
        self,
        forward: Callable[[torch.Tensor], torch.Tensor],
        input_batch: torch.Tensor,
        measured: torch.Tensor,
        omega: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor:
        if not isinstance(forward, nn.Module):
            raise TypeError("norm_stats_adapt needs the generator module, not a bare callable.")
        norms = running_stat_modules(forward)
        if not self._started:  # first batch: weights are already loaded, so reset here, once
            for m in norms:
                m.reset_running_stats()
                m.momentum = None
            self._started, self._n_modules = True, len(norms)
        forward.eval()
        for m in norms:
            m.train()
        with torch.no_grad():
            out = forward(input_batch)
            self._n_batches += 1
            return self._consistency(out, measured, mask=omega)

    def validation_metrics(
        self,
        forward: Callable[[torch.Tensor], torch.Tensor],
        measured: torch.Tensor,
        omega: torch.Tensor,
    ) -> Mapping[str, torch.Tensor]:
        return {}
