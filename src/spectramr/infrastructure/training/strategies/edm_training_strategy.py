"""Karras EDM Training Strategy (PR-10 / M2).

Plan: TODO/backlog_paradigm_expansion_roadmap.md §PR-10.

Plugs the existing EDM noise-schedule + preconditioning primitives
(``spectramr.models.diffusion.edm_schedule``) into the diffusion training
loop so that ``training.diffusion.parameterization=edm`` selects the
Karras formulation instead of DDPM ε-prediction.

Reference: Karras et al. "Elucidating the Design Space of Diffusion-Based
Generative Models" (NeurIPS 2022).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.training.step_io import TrainingStepInput

from .diffusion import DiffusionTrainingStrategy
from .engine import LossTerm, Prediction, PreparedInputs, StepContext
from .engine.inline_objective import InlineObjectiveMixin
from .listed_loss_build import pair_term
from .target_role_fold import target_role_computer

logger = logging.getLogger(__name__)

_EDM_KNOBS = frozenset({"sigma_min", "sigma_max", "sigma_data"})
_RUNG_STASHES = (
    "_zf_measurement",
    "_rung_mask",
    "_rung_measured_maps",
    "_rung_gain_proposals",
    "_rung_guide_proposals",
    "_rung_input_fingerprint",
    "_ensemble_members",
    "_residual_rung",
    "_calibration_rung",
)


class EDMTrainingStrategy(InlineObjectiveMixin, DiffusionTrainingStrategy):
    """Diffusion strategy with Karras EDM noise schedule + preconditioning."""

    capabilities = replace(DiffusionTrainingStrategy.capabilities, paradigm="edm")

    #: Loss ownership (issue #1918). The EDM denoising term is ``score_matching``; declared
    #: ``losses.image_losses`` are folded onto it against the clean target.
    required_losses: ClassVar[Mapping[str, str]] = {
        "score_matching": "image_losses",
    }
    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset({"score_matching"})
    inline_losses: ClassVar[frozenset[str]] = frozenset()
    folds_image_losses: ClassVar[bool] = True
    empty_loss_stack_is_design: ClassVar[bool] = True
    #: The only reader of ``training.diffusion.parameterization``; elsewhere the key raises.
    reads_parameterization: ClassVar[bool] = True
    _step_computer = target_role_computer

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        from spectramr.models.diffusion.edm_schedule import EDMNoiseSchedule

        diff_cfg = getattr(self.config.training, "diffusion", None)
        edm_cfg = getattr(diff_cfg, "edm", None) or {}
        if not isinstance(edm_cfg, dict):
            edm_cfg = edm_cfg.model_dump()
        unread = sorted(set(edm_cfg) - _EDM_KNOBS)
        if unread:
            raise ValueError(
                f"training.diffusion.edm declares {unread}, which EDMTrainingStrategy does not "
                "read (validation is one preconditioned denoise at sigma_data, so no sampler "
                f"consumes rho or num_steps); allowed: {sorted(_EDM_KNOBS)}."
            )
        self._sigma_data = float(edm_cfg.get("sigma_data", 0.5))
        self._edm_schedule = EDMNoiseSchedule(
            **{k: edm_cfg[k] for k in ("sigma_min", "sigma_max") if k in edm_cfg}
        )
        if diff_cfg is not None:
            param = getattr(diff_cfg, "parameterization", None) or getattr(diff_cfg, "type", None)
            if param != "edm":
                logger.info(
                    "EDMTrainingStrategy active but training.diffusion.parameterization=%s — "
                    "the loop still uses Karras schedule and preconditioning by default.",
                    param,
                )

    def _generate_validation_prediction(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        timestep: torch.Tensor,
        batch_data: Any,
        kwargs: dict,
        **_rung: Any,
    ) -> torch.Tensor:
        """One preconditioned denoise of the target noised at ``sigma_data``, as training fits it."""
        for stash in _RUNG_STASHES:
            setattr(self, stash, None)
        from spectramr.infrastructure.training.strategies.validation_rng import (
            fixed_validation_draws,
        )
        from spectramr.models.diffusion.edm_schedule import edm_preconditioning_coefficients

        b = target_batch.shape[0]
        view = (b, *([1] * (target_batch.dim() - 1)))
        sigma = torch.full((b,), self._sigma_data, device=target_batch.device)
        c_skip, c_out, c_in, c_noise = edm_preconditioning_coefficients(sigma, self._sigma_data)
        with fixed_validation_draws(target_batch.device, kwargs.get("batch_idx")):
            noised = target_batch + torch.randn_like(target_batch) * sigma.view(view)
        f = self.env.generator(c_in.view(view) * noised, c_noise)
        return c_skip.view(view) * noised + c_out.view(view) * f

    def _own_terms(self) -> tuple[LossTerm, ...]:
        def weighted(ctx: StepContext) -> tuple[torch.Tensor, ...]:
            return ctx.graded.pred, ctx.target, ctx.prepared.batch_context["weight"]

        return (pair_term(self, "loss_edm", "score_matching", weighted),)

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        """Sample sigma per Karras log-normal and apply the preconditioning."""
        gen = getattr(self.env, "generator", None)
        if gen is None:
            raise ValueError("EDMTrainingStrategy needs env.generator; none is set.")
        if not getattr(unwrap_model(gen), "consumes_time", True):
            raise ValueError(
                f"{type(unwrap_model(gen)).__name__} builds no time embedding, so it cannot be a "
                "denoiser F(x, c_noise): one map would be fitted to every noise level. Declare the "
                "backbone's time_dim."
            )

        from spectramr.models.diffusion.edm_schedule import (
            edm_loss_weight,
            edm_preconditioning_coefficients,
        )

        # The prepared target, not ``batch["target"]``: it carries ``pre_loss_target``.
        clean = step.target_batch
        if clean is None:
            raise ValueError("EDMTrainingStrategy needs a target batch; none was passed.")

        b = clean.shape[0]
        sigma = self._edm_schedule.sample_sigma(b, device=self.device)
        noise = torch.randn_like(clean) * sigma.view(b, *([1] * (clean.dim() - 1)))
        noised = clean + noise

        c_skip, c_out, c_in, c_noise = edm_preconditioning_coefficients(sigma, self._sigma_data)
        c_skip = c_skip.view(b, *([1] * (clean.dim() - 1)))
        c_out = c_out.view(b, *([1] * (clean.dim() - 1)))
        c_in = c_in.view(b, *([1] * (clean.dim() - 1)))

        # Karras pred-x0 formulation: D(noised, sigma) = c_skip * noised + c_out * F(c_in * noised, c_noise)
        #
        # Hoisted out of the call so the snapshot can capture the tensor the
        # network ACTUALLY receives. ``noised`` alone would be a subtler version
        # of the same lie the contract exists to stop: the input is
        # PRECONDITIONED, and c_in varies by two orders of magnitude across the
        # sigma schedule, so the two do not even share a dynamic range.
        model_input = c_in * noised
        self._declare_model_input(
            {"model_input": model_input, "noised": noised, "target": clean},
            # Explicit and empty: none of these is k-space by NAME. The
            # canonical keys are unioned in from the config SSOT when the arm
            # declares k-space data -- hence the names.
            in_kspace_keys=set(),
            extra={
                "model_input_key": "model_input",
                "note": (
                    "EDM feeds the preconditioned c_in * noised, formed inside "
                    "this step; 'noised' (clean + sigma*eps) is shown beside it "
                    "for contrast and is NOT what the network sees. "
                    "'first_steps/input_prepared' is PRE-noising."
                ),
            },
        )
        return PreparedInputs(
            model_input,
            batch_context={
                "gen": gen,
                "c_noise": c_noise,
                "c_skip": c_skip,
                "c_out": c_out,
                "noised": noised,
                "weight": edm_loss_weight(sigma, self._sigma_data).view(
                    b, *([1] * (clean.dim() - 1))
                ),
                "target": clean,
            },
        )

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        """The denoised estimate ``c_skip * noised + c_out * F``."""
        ctx = prepared.batch_context
        f = ctx["gen"](prepared.model_input, ctx["c_noise"])
        return Prediction(ctx["c_skip"] * ctx["noised"] + ctx["c_out"] * f)
