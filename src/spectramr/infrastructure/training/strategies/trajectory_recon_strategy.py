"""Spiral trajectory-recovery training strategy (exp_vf_35 G4).

Supervises the model's estimated trajectory deviation ``Δk̂`` against the
*measured* deviation ``Δk_true = trajectory_measured − trajectory_nominal`` (the
field-camera measurement kasper uniquely provides). This is the only
differentiable training path: ``Δk̂ = G_θ(k_nominal)`` is pure-torch (conv1d +
cumsum) so ``‖Δk̂ − Δk_true‖`` trains θ, whereas a through-NUFFT image objective
cannot reach θ (torchkbnufft does not pass gradients to the trajectory — wiring
a sharpness objective to train θ would be an inert mechanism, pitfall #16).

Validation grades ``Δk̂`` against ``Δk_true`` with the guarded
``k_space_trajectory_rmse`` metric (``_score_trajectory``): the guard's shape
check returns NaN for a Cartesian-vs-spiral mismatch, so a wrong-parametrisation
estimate is never silently graded.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import HeldOutLevelKind, LifecycleStage
from spectramr.core.metrics.k_space_trajectory_rmse import KSpaceTrajectoryRMSE
from spectramr.core.metrics.registry import shared_metric
from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.loss_folding import declared_loss_weights
from spectramr.models.capabilities import StrategyCapabilities

from .engine import LossInputs, LossTerm, Prediction, PreparedInputs
from .engine.inline_objective import InlineObjectiveMixin
from .engine.terms import Term, graded_loss

logger = logging.getLogger(__name__)

__all__ = ["TrajectoryReconstructionStrategy"]


class TrajectoryReconstructionStrategy(InlineObjectiveMixin, BaseTrainingStrategy):
    """Supervise a spiral ``Δk̂`` against the measured trajectory deviation."""

    validation_skips_input_preparation = (
        "the model input is the nominal trajectory; the loaded image input is unused"
    )

    @classmethod
    def held_out_level_blocker(cls, config: object, kind: HeldOutLevelKind) -> str | None:
        return (
            f"{cls.__name__} grades a non-Cartesian (spiral) trajectory estimate against the "
            f"measured deviation; it has no held-out {kind} operator for a non-Cartesian trajectory"
        )

    capabilities = StrategyCapabilities(
        paradigm="trajectory_recon",
        emitted_metrics=frozenset(
            {"val_traj_reference_real", "val_traj_rmse", "val_traj_endpoint_err"}
        ),
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    inference_requires: ClassVar[str | None] = (
        "Its generator maps a nominal k-space trajectory to a trajectory correction, "
        "not an image."
    )

    #: The objective is the trajectory-deviation MSE, weighted by its ``mse`` entry; the pair is
    #: (Δk̂, Δk_true), not an image, so no image loss is folded on top.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l2"})
    folds_image_losses: ClassVar[bool | None] = False

    def _setup_strategy_specific_components(self) -> None:
        cfg = getattr(self.config.training, "trajectory_recon", None)
        # Read + validate + stamp the knobs (pitfall #15).
        self._read_measured = bool(getattr(cfg, "read_measured_trajectory", True))
        self._trajectory_units = str(getattr(cfg, "trajectory_units", "cycles_per_fov"))
        self._self_supervised_sharpness = bool(getattr(cfg, "self_supervised_sharpness", False))
        self._sharpness_weight = float(getattr(cfg, "sharpness_weight", 0.0))
        if not self._read_measured:
            raise ValueError(
                "trajectory_recon.read_measured_trajectory=false is not supported: the "
                "supervised Δk target is the measured trajectory minus the nominal one."
            )
        if self._self_supervised_sharpness:
            # The self-supervised sharpness objective needs a differentiable
            # through-NUFFT recon, which torchkbnufft does not provide (no
            # trajectory autograd). Raise rather than silently no-op (pitfall #15);
            # the supervised Δk loss is the working mechanism.
            raise ValueError(
                "trajectory_recon.self_supervised_sharpness=true is not wired: the "
                "NUFFT backend does not pass gradients to the trajectory, so a "
                "through-NUFFT sharpness objective cannot train θ. Use the "
                "supervised Δk loss (self_supervised_sharpness=false)."
            )
        if declared_loss_weights(self.config).get("l2") is None:
            raise ValueError(
                "TrajectoryReconstructionStrategy trains a Δk MSE whose weight lives on "
                "losses.image_losses: declare `- {name: l2, weight: <w>}`."
            )
        self._traj_metric = KSpaceTrajectoryRMSE()
        logger.info(
            "[TrajectoryRecon] read_measured=%s units=%s sharpness=%s",
            self._read_measured,
            self._trajectory_units,
            self._self_supervised_sharpness,
        )

    def _norm_traj(self, t: torch.Tensor) -> torch.Tensor:
        """Coerce a collated trajectory to ``[B, N, 2]`` (drop leading singleton dims)."""
        t = t.float()
        while t.dim() > 3 and t.shape[0] == 1:
            t = t.squeeze(0)
        if t.dim() > 3:  # [B, n_acq, N, 2] → fold arms into batch
            t = t.flatten(0, t.dim() - 3)
        return t

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        """Nominal trajectory in; the graded target is the measured deviation from it."""
        batch = self._resolve_legacy_batch(step.batch, step.extras)
        k_nom = read_batch_field(batch, "trajectory_nominal")
        k_meas = read_batch_field(batch, "trajectory_measured")
        if k_nom is None or k_meas is None:
            raise ValueError(
                "trajectory_recon requires trajectory_nominal + trajectory_measured "
                "in the batch (ismrmrd_kspace.emit_paired_trajectory=true)."
            )
        k_nom = self._norm_traj(k_nom)
        return PreparedInputs(k_nom, batch_context={"target": self._norm_traj(k_meas) - k_nom})

    def _step_pair(
        self, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
    ) -> LossInputs:
        dk_hat, dk_true = prediction.output, prepared.batch_context["target"]
        self._last_visual_pred, self._last_visual_target = dk_hat.detach(), dk_true.detach()
        return LossInputs(pred=dk_hat, target=dk_true)

    def _own_terms(self) -> tuple[LossTerm, ...]:
        return (Term("traj_mse", graded_loss("l2"), "l2"),)

    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        trajectory_measured: torch.Tensor | None = None,
        trajectory_nominal: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        if trajectory_measured is None or trajectory_nominal is None:
            return {"val_traj_reference_real": 0.0}
        with torch.no_grad():
            k_nom = self._norm_traj(trajectory_nominal)
            k_meas = self._norm_traj(trajectory_measured)
            dk_true = k_meas - k_nom
            dk_hat = self.generator_model(k_nom)
        result: dict[str, float] = {"val_traj_reference_real": 1.0}
        result.update(self._score_trajectory(dk_hat, dk_true))
        return result

    def _score_trajectory(
        self, estimate: torch.Tensor | None, reference: torch.Tensor | None
    ) -> dict[str, float]:
        """Grade Δk̂ against Δk_true with the guarded trajectory metric.

        Self-gates on both tensors present; the metric returns NaN (and we omit
        the key) on a parametrisation mismatch — never a silent grade (pitfall #16).
        """
        if estimate is None or reference is None:
            return {}
        rmse = self._traj_metric(estimate, reference)
        if rmse != rmse:
            raise ValueError("TrajectoryRecon: estimate and reference trajectories are not comparable.")
        distance = shared_metric("trajectory_endpoint_distance", estimate.device)
        endpoint = float(distance(estimate, reference))
        return {
            "val_traj_rmse": float(rmse),
            "val_traj_endpoint_err": endpoint,
            "val_traj_reference_real": 1.0,
        }
