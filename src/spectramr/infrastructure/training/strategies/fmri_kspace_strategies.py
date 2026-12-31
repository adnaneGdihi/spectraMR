"""fMRI k-space strategies — §§1 and 2 of the fMRI plan.

* :class:`SpatiotemporalAdaptiveSFCReconStrategy`
  (``spatiotemporal_adaptive_sfc_recon``) — L1 reconstruction of the
  ``(x, y, z, t)`` BOLD volume. No quasi-conformal map is produced on this
  route, so a declared Beltrami weight raises.

* :class:`BeltramiEPIDistortionStrategy`
  (``beltrami_epi_distortion``) — estimates the susceptibility-driven
  EPI distortion as a B0 field map, then applies the closed-form
  Beltrami coefficient to the predicted displacement. The
  :func:`beltrami_from_b0` helper guarantees the warp is quasi-conformal.

References:
    [1] Feinberg et al., "Multiplexed EPI for sub-second whole brain
        fMRI", *PLOS ONE*, 5(12), 2010.
    [9] Andersson et al., "How to correct susceptibility distortions",
        *NeuroImage*, 20(2), 2003.
    [10] Jezzard & Balaban, *Magn. Reson. Med.*, 34(1), 1995.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage, Regime, Task
from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.physics.epi_forward import (
    apply_epi_distortion,
    beltrami_from_b0,
)
from spectramr.infrastructure.training.builders.environment import TrainingEnvironment
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.loss_folding import declared_loss_weights
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
    validation_prepared_input,
)
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.elementary import shared_loss

from .engine import LossTerm, PreparedInputs, StepContext
from .engine.inline_objective import InlineObjectiveMixin
from .engine.terms import Term, graded_loss


class SpatiotemporalAdaptiveSFCReconStrategy(InlineObjectiveMixin, BaseTrainingStrategy):
    """fMRI reconstruction under an L1 fidelity term.

    No scan order is built (#2363) and nothing predicts a Beltrami coefficient,
    so ``lambda_mu`` and ``lambda_t`` must be zero; the control arm runs so.
    """

    capabilities = StrategyCapabilities(
        paradigm="spatiotemporal_adaptive_sfc_recon",
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    #: Validation is one ``generator(x)`` forward graded as an image, which this family runs.
    inference_family: ClassVar[str | None] = "reconstruction"

    #: The whole objective is the inline L1 fidelity term; no builder module is folded (#1768).
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l1"})
    folds_image_losses: ClassVar[bool | None] = False

    def __init__(self, env: TrainingEnvironment, **kwargs: Any) -> None:
        super().__init__(env=env, **kwargs)
        cfg = getattr(self.config.training, "spatiotemporal_adaptive_sfc_recon", None)
        lambda_mu = float(getattr(cfg, "lambda_mu", 0.01)) if cfg else 0.01
        lambda_t = float(getattr(cfg, "lambda_t", 0.01)) if cfg else 0.01
        if lambda_mu > 0.0 or lambda_t > 0.0:
            raise ValueError(
                f"{type(self).__name__}: lambda_mu={lambda_mu:g}, lambda_t={lambda_t:g} "
                "declare a Beltrami regulariser, but nothing on this route predicts a Beltrami "
                "coefficient or a scan order to regularise. Set "
                "training.spatiotemporal_adaptive_sfc_recon.lambda_mu and lambda_t to 0.0."
            )
        if declared_loss_weights(self.config).get("l1") is None:
            raise ValueError(
                "SpatiotemporalAdaptiveSFCReconStrategy computes an inline L1 term whose "
                "weight lives on losses.image_losses: declare `- {name: l1, weight: <w>}`."
            )

    def _own_terms(self) -> tuple[LossTerm, ...]:
        return (Term("spatiotemporal_sfc_recon", graded_loss("l1"), "l1"),)


class BeltramiEPIDistortionStrategy(InlineObjectiveMixin, BaseTrainingStrategy):
    """EPI distortion correction with a Beltrami-quasiconformal warp.

    The generator predicts a B0 field map (Hz). The strategy converts
    the field to a displacement, applies it to the undistorted target,
    and matches the simulated EPI to the observation.
    """

    inference_requires: ClassVar[str | None] = (
        "Its generator predicts a B0 displacement field, not an image."
    )

    #: EPI readout physics, tagged for BOTH regimes that use an EPI readout -- a
    #: precise claim, not an inflated one. The generator predicts a dB0 field (Hz),
    #: apply_epi_distortion simulates the readout INLINE (real gyromagnetic ratio,
    #: phase-encode displacement only) and the residual matches it to the
    #: observation: physics-in-the-loop with no silent fallback.
    #:
    #: HONESTY NOTE: this models the EPI READOUT, not the BOLD signal. It is what
    #: backs mri_functional's PARTIAL claim, and mri_functional therefore means
    #: 'distortion correction exists', NOT 'BOLD modelling exists'. Reaching LIVE
    #: still needs tSNR/GLM losses, a BOLD metric and a real BOLD recon strategy.
    #: Its four fmri_* siblings are deliberately UNTAGGED (they degrade to plain
    #: L1/DSM without their conformal inputs). See docs/reference/workflow_backlog.md.
    capabilities: ClassVar[StrategyCapabilities] = StrategyCapabilities(
        paradigm="beltrami_epi_distortion",
        workflows=frozenset({Regime.FUNCTIONAL, Regime.DIFFUSION_WEIGHTED}),
        tasks=frozenset({Task.RECONSTRUCTION}),
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    #: The objective is the simulated-EPI residual plus the mu penalty, both
    #: inline; no builder module is folded (#1768).
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"beltrami_epi_residual"})
    #: One field explains every channel of the target, the volumes of a run among them.
    renders_target_series: ClassVar[bool] = True
    folds_image_losses: ClassVar[bool | None] = False

    def __init__(self, env: TrainingEnvironment, **kwargs: Any) -> None:
        super().__init__(env=env, **kwargs)
        cfg = getattr(self.config.training, "beltrami_epi_distortion", None)
        t_esp = getattr(cfg, "t_esp", 0.5e-3) if cfg else 0.5e-3
        self.t_esp = t_esp if t_esp == "batch" else float(t_esp)
        self.lambda_mu = float(getattr(cfg, "lambda_mu", 0.01)) if cfg else 0.01
        if declared_loss_weights(self.config).get("beltrami_epi_residual") is None:
            raise ValueError(
                "BeltramiEPIDistortionStrategy computes the simulated-EPI residual inline; "
                "its weight lives on losses.image_losses: declare "
                "`- {name: beltrami_epi_residual, weight: <w>}`."
            )
        pe_axis = getattr(self.config.data, "phase_encode_axis", None)
        if pe_axis not in (-2, -1):
            raise ValueError(
                "BeltramiEPIDistortionStrategy requires data.phase_encode_axis (-2 or -1); "
                f"got {pe_axis!r}."
            )
        self.phase_encode_axis = int(pe_axis)

    def _echo_spacing(self, batch: Any) -> float | torch.Tensor:
        """Seconds per phase-encode line: the declared ones, or ``[B, 1, 1, 1]`` off the batch,
        negative for a train read the other way."""
        if self.t_esp != "batch":
            return self.t_esp
        keys = ("echo_spacing_s", "phase_encode_polarity")
        spacing, polarity = (read_batch_field(batch, key) for key in keys)
        if spacing is None or polarity is None:
            raise ValueError(
                "training.beltrami_epi_distortion.t_esp: batch needs a batch with "
                f"{keys}, which data.scanner_twin item: series serves."
            )
        signed = spacing.to(self.device, non_blocking=True) * polarity.to(
            self.device, non_blocking=True
        )
        return signed.reshape(-1, 1, 1, 1)

    def _own_terms(self) -> tuple[LossTerm, ...]:
        """The re-distorted target against the input, and a soft penalty on large warps."""
        return (
            Term("beltrami_epi_residual", self._residual, "beltrami_epi_residual"),
            Term("beltrami_epi_mu_reg", self._mu_penalty, self.lambda_mu),
        )

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        return PreparedInputs(
            step.input_batch,
            batch_context={"target": step.target_batch, "t_esp": self._echo_spacing(step.batch)},
        )

    def _residual(self, ctx: StepContext) -> torch.Tensor:
        simulated = apply_epi_distortion(
            ctx.step.target_batch,
            ctx.graded.pred,
            t_esp=ctx.prepared.batch_context["t_esp"],
            phase_encode_axis=self.phase_encode_axis,
        )
        return shared_loss("l1")(simulated, ctx.step.input_batch)

    def _mu_penalty(self, ctx: StepContext) -> torch.Tensor:
        mu = beltrami_from_b0(
            ctx.graded.pred,
            t_esp=ctx.prepared.batch_context["t_esp"],
            phase_encode_axis=self.phase_encode_axis,
        )
        return mu.abs().pow(2).mean()

    @torch.no_grad()
    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        *,
        batch_data: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Grade the predicted field by the EPI image it predicts.

        The generator emits a field in Hz, so scoring its output against the
        undistorted target compares incommensurable quantities (#1768). The target
        warped by the predicted field is graded against the observed EPI instead,
        through the registry metrics computer; there is no exact inverse warp to
        grade a corrected image with.
        """
        t_esp = self._echo_spacing(batch_data)
        input_batch = validation_prepared_input(self, input_batch.to(self.device, non_blocking=True))
        target_batch = target_batch.to(self.device, non_blocking=True)
        self.generator_model.eval()
        delta_b0 = self.generator_model(input_batch)
        simulated = apply_epi_distortion(
            target_batch, delta_b0, t_esp=t_esp, phase_encode_axis=self.phase_encode_axis
        )
        # Of the observed run, how much the predicted field explains that no field does not.
        self._observe_condition(
            simulated, target_batch, input_batch, batch_data, kwargs.get("batch_idx")
        )
        computer = self._get_validation_metrics_computer(self.config)
        metrics = {
            f"val_{name}": value
            for name, value in computer.compute(simulated, input_batch).items()
        }
        metrics["val_beltrami_epi_residual"] = shared_loss("l1")(simulated, input_batch)
        return metrics


__all__ = [
    "BeltramiEPIDistortionStrategy",
    "SpatiotemporalAdaptiveSFCReconStrategy",
]
