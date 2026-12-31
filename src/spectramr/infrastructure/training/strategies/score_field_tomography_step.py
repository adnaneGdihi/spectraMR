"""Loss terms of :class:`ScoreFieldTomographyStrategy`."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.physics.hermitian import enforce_hermitian
from spectramr.infrastructure.training.strategies.engine import LossTerm, StepContext
from spectramr.infrastructure.training.strategies.engine.terms import Term
from spectramr.infrastructure.training.strategies.listed_loss_build import pair_term


def own_terms(self: Any) -> tuple[LossTerm, ...]:
    """The sigma^2-weighted score of ``x`` and ``c``, and the Hermitian residual as a monitor."""

    def x_operands(ctx: StepContext) -> tuple[torch.Tensor, ...]:
        sigma = ctx.prepared.batch_context["sigma"]
        return ctx.graded.pred, ctx.target, sigma.view(-1, 1, 1, 1) ** 2

    def c_operands(ctx: StepContext) -> tuple[torch.Tensor, ...]:
        sigma = ctx.prepared.batch_context["sigma"]
        mu = (sigma.view(-1, 1) ** 2) * (self.cond_dim / max(self._dim_x, 1))
        return ctx.prediction.intermediates[0], ctx.prepared.batch_context["score_c"], mu

    def herm_residual(ctx: StepContext) -> torch.Tensor:
        # Hermitian-residual check used at integration-test time (Phase 0/3 interlock).
        with torch.no_grad():
            k = fft2c(ctx.prepared.model_input)
            return (k - enforce_hermitian(k)).abs().mean()

    return (
        pair_term(self, "score_field_loss_x", "score_matching", x_operands),
        pair_term(self, "score_field_loss_c", "conditional_score_matching", c_operands),
        Term("score_field_herm_residual", herm_residual, None),
    )
