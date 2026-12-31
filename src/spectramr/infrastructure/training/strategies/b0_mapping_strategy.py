from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.listed_loss_build import build_listed_losses
from spectramr.infrastructure.training.strategies.loss_folding import declared_loss_weights
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
    validation_prepared_input,
)
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.static_weight import static_loss_weight

from .engine import LossTerm, Prediction, PreparedInputs
from .engine.inline_objective import InlineObjectiveMixin
from .engine.terms import Term

_LNCC = "local_cross_correlation_loss"
_SMOOTH = "smoothness_loss"

class B0MappingStrategy(InlineObjectiveMixin, BaseTrainingStrategy):
    """Deformable registration-based image alignment (NOT B0 field estimation).

    HONESTY NOTE (audit 2026-07): despite the ``b0_mapping`` name, this strategy
    does **not** estimate a B0 off-resonance field map in Hz. Its
    training step runs a generic deformable image registration:

        corrected, flow = generator(moving, fixed)
        loss = λ_sim · LNCC(corrected, fixed) + λ_smooth · Smoothness(flow)

    The network output ``flow`` is a **spatial displacement field (pixels)**, not
    off-resonance in Hz, and there is **no** phase-evolution forward model
    (``φ = 2π·B0·t``) and **no** multi-echo phase-difference fit anywhere in the
    loss. Grading ``flow`` with an image-similarity metric therefore certifies
    registration quality, not field-map accuracy (metric↔claim mismatch,
    pitfall #18). Do not read the output as a field map.

    For genuine B0 field estimation from multi-echo phase (conjugate-product
    phase difference + Tikhonov solve, graded in Hz against a reference with
    ``core.metrics.b0_field_rmse.B0FieldRMSE``) use
    :class:`~spectramr.infrastructure.training.strategies.multi_echo_b0_fit_strategy.MultiEchoB0FitStrategy`
    (SSOT: ``infrastructure.physics.b0_mapping``).

    Loss terms
    ----------
    - **LNCC** (``local_cross_correlation_loss`` entry): local normalised
      cross-correlation image similarity between the warped moving image and the
      fixed image (intensity-invariant; minimised as a negative correlation).
    - **Smoothness** (``smoothness_loss`` entry): ``||∇flow||²`` on
      the *deformation field* (not a B0 field) to keep the warp diffeomorphic.

    Attributes:
        lncc_loss: LocalCrossCorrelationLoss image-similarity term.
        smooth_loss: SmoothnessLoss deformation-field regulariser.
        device: Computation device (CUDA/CPU).

    References:
        - Balakrishnan et al. (2019): VoxelMorph — unsupervised deformable registration.
        - Hutton et al. (2002): Image registration: Part II.
    """

    #: Loss ownership: both terms are weighed inline and built from their list entries.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({_LNCC, _SMOOTH})
    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset({_LNCC, _SMOOTH})
    folds_image_losses: ClassVar[bool | None] = False

    capabilities = StrategyCapabilities(
        paradigm="b0_mapping",
        emitted_metrics=frozenset({"val_lncc"}),
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    def __init__(self, env=None, **kwargs):
        super().__init__(env=env, **kwargs)

        # Model is already initialized in env.generator via TrainingEnvironmentDirector
        # self.model = self.env.generator

        declared = declared_loss_weights(self.config)
        missing = [n for n in (_LNCC, _SMOOTH) if n not in declared]
        if missing:
            raise ConfigurationError(
                f"B0MappingTrainingStrategy requires list entries for {missing} "
                "(it replaces the retired losses.registration block)."
            )
        built = build_listed_losses(
            self.config.losses, (_LNCC, _SMOOTH), getattr(self, "device", torch.device("cpu"))
        )
        self.lncc_loss, self.smooth_loss = built[_LNCC], built[_SMOOTH]

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        """The model takes (moving, fixed): input is 64mT, target is 3T."""
        if step.input_batch is None or step.target_batch is None:
            raise ValueError("Batch must contain 'input' and 'target' for B0 estimation.")
        return PreparedInputs(step.input_batch, batch_context={"target": step.target_batch})

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        corrected, flow = self.env.generator(prepared.model_input, prepared.batch_context["target"])
        return Prediction(corrected, intermediates=[flow])

    def _own_terms(self) -> tuple[LossTerm, ...]:
        """LNCC is negative and minimised; smoothness grades the deformation field."""
        w_sim, w_smooth = self._objective_weights()
        return (
            Term("sim_loss", lambda ctx: self.lncc_loss(ctx.graded.pred, ctx.target), w_sim),
            Term(
                "smooth_loss",
                lambda ctx: self.smooth_loss(ctx.prediction.intermediates[0]),
                w_smooth,
            ),
        )

    def _objective_weights(self) -> tuple[float, float]:
        table = self._weight_table
        return static_loss_weight(table, _LNCC), static_loss_weight(table, _SMOOTH)

    def _objective(self, loss_sim: torch.Tensor, loss_smooth: torch.Tensor) -> torch.Tensor:
        """``val_loss``: the training terms' weighted sum."""
        w_sim, w_smooth = self._objective_weights()
        return w_sim * loss_sim + w_smooth * loss_smooth

    @torch.no_grad()
    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Validation step for registration."""

        # Base class validation_step already unpacks input/target
        # input_batch: moving, target_batch: fixed

        with torch.no_grad():
            self.env.generator.eval()

            input_batch = validation_prepared_input(self, input_batch)
            # Forward pass
            corrected, flow = self.env.generator(input_batch, target_batch)

            loss_sim = self.lncc_loss(corrected, target_batch)
            objective = self._objective(loss_sim, self.smooth_loss(flow))

            # Log images occasionally
            if (
                hasattr(self, "logging_service")
                and self.logging_service
                and hasattr(self.logging_service, "step")
                and hasattr(self.config, "logging")
                and self.logging_service.step % self.config.logging.intervals.log == 0
            ):
                self.logging_service.log_images(
                    "val/corrected", corrected, self.logging_service.step
                )
                self.logging_service.log_images(
                    "val/flow", flow[:, 0:1], self.logging_service.step
                )  # Viz Y-flow

            self.env.generator.train()

        return {"val_loss": objective.detach(), "val_lncc": loss_sim.detach()}
