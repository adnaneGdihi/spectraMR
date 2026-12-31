"""Teichmüller-scheduled cold diffusion (§6 of the SFC plan).

Wires the standalone :class:`TeichmullerScheduleHead` into a cold-
diffusion-style training loop. The schedule head produces a per-step
radial parameter ``r(t)`` along the Teichmüller geodesic between two
endpoint Beltrami coefficients ``(μ_0, μ_T)``; the resulting per-step
``μ_t`` parameterises a quasi-conformal degradation of k-space that the
cold-diffusion restorer is trained against. The geodesic regulariser
anchors the schedule to a constant-speed (constant log-dilatation)
curve, which is the natural OT-style choice between the two SFC
endpoints.

Cold-diffusion forward op (the §6 paradigm math, no longer deferred to
the generator):

1. Sample the schedule ``r(t)`` for ``t ∈ linspace(0, 1, n_steps)``.
2. Pick one step ``t*`` per minibatch and form ``μ_{t*}`` via the
   closed-form Teichmüller geodesic (``conformal_geometry`` SSOT).
3. Degrade ``target`` by a ``μ_{t*}``-parameterised k-space
   attenuation (round-trip via ``fft2c`` / ``ifft2c`` — never raw
   ``torch.fft`` on complex k-space): stronger ``|μ_{t*}|`` ⇒ more
   high-frequency suppression, the SFC analogue of the cold-diffusion
   forward degradation.
4. Restore through the generator and supervise ``L1(restored, target)``.

Because the restoration loss depends on BOTH the data and the schedule
(through ``μ_t`` → degradation strength), the schedule head receives a
batch-dependent gradient — the previous ``0.0 * μ`` no-op gave it none.

References:
    [1]  Ahlfors, *Lectures on Quasiconformal Mappings*, AMS, 2006.
    [9]  Gardiner & Lakic, *Quasiconformal Teichmüller Theory*, AMS, 2000.
    [12] Bansal et al., "Cold diffusion: Inverting arbitrary image
         transforms without noise", *NeurIPS*, 36, 2023.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.core.metrics.registry import shared_metric
from spectramr.infrastructure.distributed.owned_modules import OWNED_MODULE
from spectramr.infrastructure.training.builders.environment import TrainingEnvironment
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.engine import (
    LossTerm,
    Prediction,
    PreparedInputs,
    StepContext,
)
from spectramr.infrastructure.training.strategies.engine.inline_objective import (
    InlineObjectiveMixin,
)
from spectramr.infrastructure.training.strategies.engine.terms import Term, graded_loss
from spectramr.infrastructure.training.strategies.loss_folding import declared_loss_weights
from spectramr.infrastructure.training.strategies.teichmuller_degrade import (
    radial_beltrami_endpoint,
    sfc_degrade,
)
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.diffusion.teichmuller_schedule import (
    TeichmullerScheduleHead,
    teichmuller_mu_schedule,
)
from spectramr.models.losses.elementary import shared_loss


class TeichmullerColdDiffusionStrategy(InlineObjectiveMixin, BaseTrainingStrategy):
    """Cold-diffusion-style training with a Teichmüller-geodesic schedule.

    The strategy holds a :class:`TeichmullerScheduleHead` and two fixed
    endpoint Beltrami coefficients ``μ_0`` (trivial zero — i.e. identity
    SFC) and ``μ_T`` (a spatially-varying, maximally-warped SFC field
    constrained to the unit ball). For each training step the strategy
    samples a schedule index ``t ∈ [0, 1]``, computes the corresponding
    ``μ_t`` along the closed-form geodesic, degrades the target via a
    ``μ_t``-parameterised k-space attenuation, restores it through the
    generator, and supervises the restoration. The geodesic
    constant-speed regulariser anchors the schedule.

    All required hyperparameters live in the typed ``training.teichmuller``
    sub-block; a missing block RAISES at construction time (no silent
    fallback — CLAUDE.md pitfall #9), matching the Tier-1 audit validator
    ``validate_teichmuller_cold_diffusion``.
    """

    validation_skips_input_preparation = (
        "validation degrades the target at the last schedule step; the loaded input is not scored"
    )

    capabilities = StrategyCapabilities(
        paradigm="teichmuller_cold_diffusion",
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    inference_requires: ClassVar[str | None] = (
        "It trains a restorer on targets degraded along its own schedule and defines no sampler."
    )

    # parallel_compat: The schedule head is an owned module, DDP-wrapped and run via call_owned.
    parallel_compat = frozenset({"replicated"})

    #: Both inline terms are weighted by ``training.teichmuller`` (lambda_degrade,
    #: lambda_teichmuller), so no list entry is inline; every declared image loss folds onto
    #: (restored, target) on top of them.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset()
    folds_image_losses: ClassVar[bool | None] = True
    empty_loss_stack_is_design: ClassVar[bool] = True

    @classmethod
    def owned_module_declarations(cls, config: object) -> tuple[tuple[str, str], ...]:
        return (*super().owned_module_declarations(config), ("schedule_head", OWNED_MODULE),)

    def __init__(self, env: TrainingEnvironment, **kwargs: Any) -> None:
        super().__init__(env=env, **kwargs)
        # Typed, frozen, nested sub-block — REQUIRED. A missing block is a
        # configuration error: raise rather than silently defaulting (#9/#15).
        training = getattr(self.config, "training", None)
        cfg = getattr(training, "teichmuller", None) if training is not None else None
        if cfg is None:
            raise ValueError(
                "TeichmullerColdDiffusionStrategy requires the "
                "'training.teichmuller' sub-block (reads r_max, spatial_size, "
                "n_steps, lambda_teichmuller, mu_t_max, lambda_degrade). "
                "Add it to the experiment YAML — the strategy will not "
                "silently fall back to hard-coded defaults."
            )

        self._declared_weights = declared_loss_weights(self.config)
        if "teichmuller_geodesic" in self._declared_weights:
            # The registered loss penalises first differences of log K; the inline term
            # penalises second differences, and training.teichmuller.lambda_teichmuller owns it.
            raise ValueError(
                "losses.image_losses declares teichmuller_geodesic, but "
                "TeichmullerColdDiffusionStrategy computes its own geodesic regulariser "
                "weighted by training.teichmuller.lambda_teichmuller. Remove the entry."
            )
        if "l1" in self._declared_weights:
            # A listed l1 would fold onto the same (restored, target) pair as the inline term.
            raise ValueError(
                "losses.image_losses declares l1, but TeichmullerColdDiffusionStrategy already "
                "trains an L1 restoration term weighted by training.teichmuller.lambda_degrade. "
                "Remove the entry."
            )
        r_max = float(cfg.r_max)
        spatial = int(cfg.spatial_size)
        self.n_steps = int(cfg.n_steps)
        self.lambda_teich = float(cfg.lambda_teichmuller)
        self.lambda_degrade = float(cfg.lambda_degrade)
        mu_t_max = float(cfg.mu_t_max)

        self.schedule_head = TeichmullerScheduleHead(hidden=16, r_max=r_max)
        if self.device is not None:
            self.schedule_head = self.schedule_head.to(self.device)
        # The schedule head is learnable: register the module for DDP, then put its
        # parameters on opt_g (else it never trains). env.opt_g is READ-ONLY.
        self.register_owned_module("schedule_head", self.schedule_head)
        opt = getattr(self.env, "opt_g", None)
        if opt is not None and hasattr(opt, "param_groups"):
            existing = {p for g in opt.param_groups for p in g["params"]}
            new_params = [p for p in self.schedule_head.parameters() if p not in existing]
            if new_params:
                opt.add_param_group({"params": new_params})

        # Fixed Beltrami endpoints. This strategy is NOT an nn.Module (base +
        # mixins are plain classes), so register_buffer would AttributeError at
        # construct time — store the endpoints as plain device-resident attrs.
        #   μ_0 = 0 (identity SFC, Hilbert curve).
        self.mu0 = torch.zeros(spatial, spatial, dtype=torch.complex64, device=self.device)
        #   μ_T = a spatially-VARYING radial Beltrami field, constrained to
        #   |μ_T| ≤ mu_t_max < 1. A spatially-constant 0.5 endpoint (the old
        #   code) is a degenerate geodesic endpoint carrying no structure.
        self.muT = self._build_radial_beltrami_endpoint(spatial, mu_t_max)

        # Stamp the resolved knobs into run provenance (#15) so a downstream
        # run-summary / config dump records exactly what was used.
        self.resolved_teichmuller_config: dict[str, float | int] = {
            "r_max": r_max,
            "spatial_size": spatial,
            "n_steps": self.n_steps,
            "lambda_teichmuller": self.lambda_teich,
            "lambda_degrade": self.lambda_degrade,
            "mu_t_max": mu_t_max,
        }

    def _build_radial_beltrami_endpoint(self, spatial: int, mu_t_max: float) -> torch.Tensor:
        """Spatially-varying μ_T field with ``|μ_T| ≤ mu_t_max < 1`` (see :func:`radial_beltrami_endpoint`)."""
        return radial_beltrami_endpoint(spatial, mu_t_max, device=self.device)

    def _sample_schedule(self, device: torch.device) -> torch.Tensor:
        """Return r(t) for t ∈ linspace(0, 1, n_steps)."""
        t = torch.linspace(0.0, 1.0, self.n_steps, device=device)
        return self.call_owned("schedule_head", t)  # [n_steps]

    def _sfc_degrade(self, image: torch.Tensor, mu_t: torch.Tensor) -> torch.Tensor:
        """Apply a ``μ_t``-parameterised k-space attenuation to ``image`` (see :func:`sfc_degrade`)."""
        return sfc_degrade(image, mu_t)

    def _own_terms(self) -> tuple[LossTerm, ...]:
        def smoothness(ctx: StepContext) -> torch.Tensor:
            """Geodesic-smoothness penalty on log-dilatation second differences."""
            log_k = ctx.prepared.batch_context["dilatation"].log()
            return shared_loss("second_difference_energy")(log_k)

        return (
            Term("teich_cold_recon", graded_loss("l1"), self.lambda_degrade),
            Term("teich_cold_geodesic_smoothness", smoothness, self.lambda_teich),
            Term(
                "teich_cold_dilatation_max",
                lambda ctx: ctx.prepared.batch_context["dilatation"].max(),
                None,
            ),
        )

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        target_batch = step.target_batch
        if target_batch is None:
            raise ValueError(
                "TeichmullerColdDiffusionStrategy requires a target_batch; "
                "the cold-diffusion restoration is supervised against the "
                "clean target."
            )
        device = target_batch.device

        # Schedule for this minibatch: shape [n_steps].
        r = self._sample_schedule(device)

        # Cold-diffusion forward op: pick one schedule step, degrade the
        # target with the corresponding μ_t, and restore through the
        # generator. The step is selected via a TENSOR index (no ``.item()``
        # GPU sync in the training loop — CLAUDE.md performance rule) and
        # gathered out of r before μ_t is formed, so μ_t keeps its graph connection to
        # the schedule head.
        # Step 0 is the clean end of the pinned schedule and would only fit the identity.
        step_idx = torch.randint(1, self.n_steps, (1,), device=device)
        mu_t = teichmuller_mu_schedule(self.mu0, self.muT, r.index_select(0, step_idx)).squeeze(0)
        dilatation = (1.0 + r) / (1.0 - r).clamp_min(1e-6)
        return PreparedInputs(
            self._sfc_degrade(target_batch, mu_t),
            batch_context={"target": target_batch, "dilatation": dilatation},
        )

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        return Prediction(self.generator_model(prepared.model_input))

    @torch.no_grad()
    def validation_step(
        self, input_batch: torch.Tensor, target_batch: torch.Tensor, **kwargs: Any
    ) -> dict[str, Any]:
        """Restore the target degraded at the schedule's last step, the process training fits.

        The loader's undersampled input is never what training degrades, so it is not scored;
        the target passes the declared ``pre_loss_target`` chain as in ``train_step``.
        """
        del input_batch, kwargs
        target = self._validation_chained_target(target_batch.to(self.device, non_blocking=True))
        r_last = self._sample_schedule(target.device)[-1:]
        mu_last = teichmuller_mu_schedule(self.mu0, self.muT, r_last)[0]
        restored = self.generator_model(self._sfc_degrade(target, mu_last))
        computer = self._get_validation_metrics_computer(self.config)
        metrics = {f"val_{k}": v for k, v in computer.compute(restored, target).items()}
        metrics["val_teich_cold_recon"] = shared_metric("mae", restored.device)(restored, target)
        return metrics


__all__ = ["TeichmullerColdDiffusionStrategy"]
