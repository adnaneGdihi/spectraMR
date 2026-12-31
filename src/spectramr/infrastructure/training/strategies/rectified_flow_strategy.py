"""Rectified flow with reflow (Liu et al. 2023, *Flow Straight and Fast*).

The base phase is the straight-line velocity matching of :class:`FlowMatchingStrategy` (1-rectified
flow). Each reflow round then draws couplings ``(x0, x1 = ODE(x0))`` from the model's own
probability-flow ODE at the round's first step and continues training on them; the straightened
couplings make the next flow's paths straighter. ``loss_reflow_path_ratio`` reports the ODE path
length over the endpoint distance of the couplings just drawn (1 is a straight path).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch

from spectramr.config.schemas.training.rectified_flow import RectifiedFlowConfig
from spectramr.core.metrics.registry import shared_metric
from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.training.step_io import TrainingStepInput

from .engine import LossTerm
from .engine.terms import Term
from .flow_matching_strategy import FlowMatchingStrategy


class RectifiedFlowStrategy(FlowMatchingStrategy):
    """Velocity matching on the data coupling, then ``reflow_rounds`` rounds on ODE couplings."""

    capabilities = replace(FlowMatchingStrategy.capabilities, paradigm="rectified_flow")

    def _setup_strategy_specific_components(self) -> None:
        super()._setup_strategy_specific_components()
        cfg = getattr(self.config.training, "rectified_flow", None)
        if cfg is None:
            cfg = RectifiedFlowConfig()
        if not isinstance(cfg, RectifiedFlowConfig):
            raise TypeError(
                f"training.rectified_flow must be a RectifiedFlowConfig, got {type(cfg).__name__}."
            )
        self._reflow = cfg
        self._round_drawn = 0
        self._couplings: tuple[torch.Tensor, torch.Tensor] | None = None
        self._path_ratio: torch.Tensor | None = None

    def _reflow_round(self, epoch: int) -> int:
        """0 on the base phase, else the 1-based reflow round the epoch falls in."""
        cfg = self._reflow
        if cfg.reflow_rounds == 0 or epoch < cfg.reflow_start_epoch:
            return 0
        return min(
            cfg.reflow_rounds, (epoch - cfg.reflow_start_epoch) // cfg.reflow_round_epochs + 1
        )

    def _coupling(
        self, batch: Any, target: torch.Tensor, conditional: bool, epoch: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rnd = self._reflow_round(epoch)
        if rnd == 0:
            return super()._coupling(batch, target, conditional, epoch)
        if conditional:
            raise ValueError(
                "reflow draws unconditional couplings; a conditional_velocity generator is unsupported."
            )
        if rnd != self._round_drawn:
            self._draw_couplings(target)
            self._round_drawn = rnd
        x0s, x1s = self._couplings
        idx = torch.randint(0, x0s.shape[0], (target.shape[0],), device=target.device)
        return x0s[idx], x1s[idx]

    @torch.no_grad()
    def _draw_couplings(self, like: torch.Tensor) -> None:
        """``coupling_pairs`` pairs ``(x0 ~ N(0, I), x1 = ODE(x0))`` from the current model."""
        gen = self.env.generator
        if not self._generator_accepts_time(gen):
            raise ValueError(
                f"{type(gen).__name__}.forward takes no time argument, so it has no ODE to reflow."
            )
        steps = self._reflow.ode_steps
        length = [torch.zeros(like.shape[0], device=like.device)]

        def velocity(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            v = gen(x, t)
            length[0] = length[0] + v.flatten(1).norm(dim=1) / steps
            return v

        was_training = unwrap_model(gen).training
        gen.eval()
        try:
            x0s, x1s, ratios = [], [], []
            for _ in range(-(-self._reflow.coupling_pairs // like.shape[0])):
                length[0] = torch.zeros_like(length[0])
                x0 = torch.randn_like(like)
                x1 = self.sample(velocity, x0, n_steps=steps)
                x0s.append(x0)
                x1s.append(x1)
                straightness = shared_metric("path_length_chord_ratio", x1.device)
                ratios.append(straightness(x1, x0, path_length=length[0]))
        finally:
            gen.train(was_training)
        n = self._reflow.coupling_pairs
        self._couplings = (torch.cat(x0s)[:n], torch.cat(x1s)[:n])
        self._path_ratio = torch.cat(ratios)[:n].mean()

    def _plan_step(self, step: TrainingStepInput) -> tuple[TrainingStepInput, tuple[LossTerm, ...]]:
        terms = self._own_terms()
        # The column appears once couplings have been drawn, which this step may be the first to do.
        if self._path_ratio is not None or self._reflow_round(step.epoch) > 0:
            terms += (Term("loss_reflow_path_ratio", lambda _: self._path_ratio, None),)
        return step, terms


__all__ = ["RectifiedFlowStrategy"]
