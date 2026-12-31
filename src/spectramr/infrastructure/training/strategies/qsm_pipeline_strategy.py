"""Full QSM pipeline (PR-13 / M5).

Plan: TODO/backlog_paradigm_expansion_roadmap.md §PR-13.

End-to-end Quantitative-Susceptibility-Mapping pipeline:

    raw multi-echo phase
      → :func:`compute_field_map`         (echo combination → field B0 map)
      → :func:`laplacian_phase_unwrap`    (Schofield-Zhu unwrapping)
      → :func:`vsharp_background_removal` (V-SHARP harmonic removal)
      → :func:`tkd_dipole_inversion`      (TKD dipole inversion → χ)

All four primitives live in :mod:`spectramr.infrastructure.physics.qsm` and
are differentiable w.r.t. their inputs (FFT-based).  This strategy
chains them and computes per-stage losses against any references
provided in the batch.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

import torch

from spectramr.infrastructure.physics.qsm import (
    compute_field_map,
    laplacian_phase_unwrap,
    tkd_dipole_inversion,
    vsharp_background_removal,
)
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.models.losses.elementary import shared_loss
from spectramr.models.losses.standard_losses import mean_squared_gradient

from .engine import LossTerm
from .engine.terms import ValueTerm
from .reconstruction import ReconstructionTrainingStrategy

logger = logging.getLogger(__name__)


class QSMPipelineStrategy(ReconstructionTrainingStrategy):
    """Differentiable end-to-end QSM pipeline."""

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities, paradigm="qsm_pipeline", workflows=None
    )

    lambda_field: float = 0.1
    lambda_unwrap: float = 0.1
    lambda_background: float = 0.1
    lambda_chi: float = 1.0
    lambda_tv: float = 1e-3

    def _setup_strategy_specific_components(self) -> None:
        """Resolve QSM loss weights from the typed ``training.qsm_pipeline``
        block (pitfall #15: read + validate + stamp).

        When the block is present its Pydantic-validated fields override the
        class-attribute defaults; when absent the defaults stand. Either way the
        resolved weights are stamped into the run log so a config edit is
        observable (previously a YAML ``training.qsm_pipeline.lambda_chi`` had no
        effect — the weights were hardcoded).
        """
        super()._setup_strategy_specific_components()
        cfg = getattr(self.config.training, "qsm_pipeline", None)
        if cfg is not None:
            self.lambda_field = float(cfg.lambda_field)
            self.lambda_unwrap = float(cfg.lambda_unwrap)
            self.lambda_background = float(cfg.lambda_background)
            self.lambda_chi = float(cfg.lambda_chi)
            self.lambda_tv = float(cfg.lambda_tv)
        logger.info(
            "QSMPipelineStrategy loss weights (source=%s): lambda_field=%.4g, "
            "lambda_unwrap=%.4g, lambda_background=%.4g, lambda_chi=%.4g, "
            "lambda_tv=%.4g",
            "config" if cfg is not None else "defaults",
            self.lambda_field,
            self.lambda_unwrap,
            self.lambda_background,
            self.lambda_chi,
            self.lambda_tv,
        )

    @staticmethod
    def _isotropic_tv(x: torch.Tensor) -> torch.Tensor:
        return mean_squared_gradient(x)

    def run_pipeline(self, batch: Any) -> dict[str, torch.Tensor]:
        """Execute the four-stage pipeline; returns intermediate tensors."""
        out: dict[str, torch.Tensor] = {}

        if "phase_echoes" in batch and "TE" in batch:
            # compute_field_map needs two single-echo phase maps + two scalar
            # echo times; phase_echoes stacks echoes along dim=1 and TE holds
            # the echo times. The old 2-arg call passed the whole stack as
            # phase_te1 and the TE tensor as phase_te2 -> TypeError.
            phase = batch["phase_echoes"]
            te = batch["TE"]
            te_flat = te.reshape(-1) if torch.is_tensor(te) else torch.as_tensor(te).reshape(-1)
            if phase.shape[1] < 2 or te_flat.numel() < 2:
                return out
            field = compute_field_map(
                phase[:, 0:1], phase[:, 1:2], float(te_flat[0]), float(te_flat[1])
            )
            out["field_map"] = field
        elif "field_map" in batch:
            field = batch["field_map"]
            out["field_map"] = field
        elif "wrapped_phase" in batch:
            field = batch["wrapped_phase"]
            out["field_map"] = field
        else:
            return out

        mask = batch.get("brain_mask")
        if mask is None:
            mask = torch.ones_like(field)
        unwrapped = laplacian_phase_unwrap(field, mask=mask)
        out["unwrapped"] = unwrapped

        bg_removed = vsharp_background_removal(unwrapped, mask=mask)
        out["background_removed"] = bg_removed

        chi = tkd_dipole_inversion(bg_removed, mask)
        out["chi"] = chi
        return out

    def _plan_step(
        self, step: TrainingStepInput
    ) -> tuple[TrainingStepInput, tuple[LossTerm, ...]]:
        """The susceptibility prior, and an L1 term for each stage the batch has a reference for."""
        batch = self._resolve_legacy_batch(step.input_batch, step.extras)
        step, terms = super()._plan_step(step)
        if batch is None or isinstance(batch, torch.Tensor):
            return step, terms
        stages = self.run_pipeline(batch)
        if not stages:
            raise ValueError(
                "qsm_pipeline requires batch['phase_echoes'] (with 'TE'), 'field_map' or "
                "'wrapped_phase'; no data producer emits them, so the QSM pipeline would be "
                "silently skipped."
            )

        def fidelity(stage: str, weight: float, key: str) -> list[LossTerm]:
            ref = batch.get(key)
            if ref is None:
                return []
            return [
                ValueTerm(f"loss_{stage}", lambda _: shared_loss("l1")(stages[stage], ref), weight)
            ]

        tv = ValueTerm("loss_chi_tv", lambda _: self._isotropic_tv(stages["chi"]), self.lambda_tv)
        return step, (
            *terms,
            *fidelity("chi", self.lambda_chi, "chi_target"),
            tv,
            *fidelity("field_map", self.lambda_field, "field_target"),
            *fidelity("unwrapped", self.lambda_unwrap, "unwrapped_target"),
            *fidelity("background_removed", self.lambda_background, "background_target"),
        )
