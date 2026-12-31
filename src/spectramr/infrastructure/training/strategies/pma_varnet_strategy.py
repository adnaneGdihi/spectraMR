"""Concrete PMA-VarNet Training Strategy.

Orchestrates the training of the Physics-Driven Marker-Anchored Variational Network
(Task 5 Blueprint). Evaluates the K-cascade unrolled network against the
DigitalTwinSimulator using the unified M4 Objective Loss.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.engine import (
    LossInputs,
    LossTerm,
    Prediction,
    PreparedInputs,
    StepContext,
)
from spectramr.infrastructure.training.strategies.engine.inline_objective import (
    InlineObjectiveMixin,
)
from spectramr.infrastructure.training.strategies.engine.terms import Term
from spectramr.infrastructure.training.strategies.loss_folding import declared_loss_weights
from spectramr.infrastructure.training.strategies.simulator_builder import (
    acquired_kwargs,
    build_simulator_from_config,
    post_twin_crop_kwargs,
)
from spectramr.infrastructure.training.strategies.validation_rng import fixed_validation_draws
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.registry import create_loss

logger = logging.getLogger(__name__)

#: ``PMAGlobalLoss`` attribute -> the declared loss it weighs, refreshed each step.
_PMA_TERMS = (("lambda_l1", "l1"), ("lambda_ssim", "ssim"), ("lambda_marker", "marker_corruption"))


def cartesian_maps(mask: torch.Tensor | None, im_size: tuple[int, int]) -> dict[str, Any]:
    """Operator maps for ``Operator_A_m4`` on the ``fft2c`` grid with the twin's sampling mask."""
    return {
        "alpha": None,
        "T_kin": None,
        "B0": None,
        "S_map": None,
        "Psi": None,
        "dK": None,
        "dcf": None,
        "mask": mask,
        "im_size": im_size,
    }


class ConcretePMAVarNetStrategy(InlineObjectiveMixin, BaseTrainingStrategy):
    """Training strategy for the unrolled PMA-VarNet architecture.

    Leverages the Digital Twin Simulator to generate physical corruptions,
    then tasks the VarNet with inverting the physics using Operator_A_m4.
    """

    validation_skips_input_preparation = (
        "validation corrupts the loaded target through the twin, as training does; the loaded input never reaches the model"
    )

    #: The twin's k-space of the target is the input, so the loader-width guards do not apply.
    synthesises_model_input: ClassVar[bool] = True

    capabilities = StrategyCapabilities(
        paradigm="pma_varnet",
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    inference_requires: ClassVar[str | None] = (
        "It simulates its model input from the target with its digital twin (markers, "
        "B0, motion, sampling), so a file handed to infer is not an input it was "
        "trained or validated on."
    )

    #: PMAGlobalLoss computes the three terms on the complex multi-contrast reconstruction, each
    #: at its loss-table weight; no other image loss is folded onto that pair.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l1", "ssim", "marker_corruption"})
    folds_image_losses: ClassVar[bool | None] = False

    def __init__(
        self,
        env: Any,
        device: torch.device | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(env, device, **kwargs)
        # No device re-resolution here. `BaseTrainingStrategy.__init__` sets
        # `self.device = env.device`, which the environment director already
        # resolved through `core.compute_device` (non-negotiable 9b). The
        # overwrite this replaces ran unconditionally -- the factory never
        # passes `device`, so `device or ...` always took the right-hand side
        # -- and it silently relocated the run from `env.device` to `cuda:0`
        # on a multi-GPU node, or to CPU on a GPU-less one.

    def _setup_strategy_specific_components(self) -> None:
        """Initialize the DigitalTwinSimulator and PMA losses."""
        # 1. Build Single Source of Truth Simulator
        self.simulator = build_simulator_from_config(self.config, self.device)
        logger.info(f"Initialized Simulator: {self.simulator.marker_type} markers.")

        # 2. Loss weights from the loss-weight table, which reads both the image_losses list and
        # losses.reconstruction.lambda_*; an undeclared term is off, not its schema default.
        declared = declared_loss_weights(self.config)
        l_l1, l_ssim, l_marker = (declared.get(term, 0.0) for _, term in _PMA_TERMS)
        if not (l_l1 or l_ssim):
            raise ValueError(
                "ConcretePMAVarNetStrategy needs a declared l1 or ssim weight "
                "(losses.image_losses or losses.reconstruction.lambda_l1 / lambda_ssim)."
            )

        # Create the comprehensive PMA-VarNet explicit loss
        self.pma_loss = create_loss(
            "pma_global", lambda_l1=l_l1, lambda_ssim=l_ssim, lambda_marker=l_marker
        ).to(self.device)

    def _own_terms(self) -> tuple[LossTerm, ...]:
        def pma_global(ctx: StepContext) -> torch.Tensor:
            """The global M4 objective.

            The marker term pins the marker region to the target the L1 term uses, so the two
            terms never disagree on it (#2381).
            """
            for lam, term in _PMA_TERMS:
                setattr(self.pma_loss, lam, self._live_loss_weight(term))
            return self.pma_loss(
                prediction=ctx.graded.pred,
                target=ctx.target,
                marker_mask=ctx.prepared.batch_context["marker_mask"],
                marker_prior=ctx.target,
            )

        return (Term("loss_pma_global", pma_global, 1.0),)

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        """Corrupt the clean multi-contrast target ``[B, C, H, W]`` through the twin.

        The loaded input is not used; the VarNet's measurement is the twin's k-space.
        """
        target_batch = step.target_batch
        B, C, H, W = target_batch.shape

        # Complex cast if real-stacked [B, 2, H, W] representing 1 contrast
        if not target_batch.is_complex():
            if C == 2:
                target_complex = torch.complex(target_batch[:, 0:1], target_batch[:, 1:2])
            else:
                target_complex = torch.complex(target_batch, torch.zeros_like(target_batch))
        else:
            target_complex = target_batch

        if post_twin_crop_kwargs(self):
            raise ValueError(
                "PMA-VarNet's data consistency acts on the whole slice's k-space, so it cannot "
                "train on a post-twin crop; set data.sampling.patch_size to the slice"
            )
        # 1. Run Digital Twin Simulator
        with torch.no_grad():
            corrupted_complex, _marker_prior, _joint_clean = self.simulator(
                target_complex, **acquired_kwargs(step.batch, target_complex)
            )
            # The simulator returns (corrupted_image, marker_prior, joint_clean);
            # the binary marker ROI mask is a separate attribute (as in
            # vf_admm / virtual_fiducial). The old 3-tuple unpack mislabeled
            # marker_prior as the mask and joint_clean as the prior.
            marker_mask = self.simulator.marker_mask.to(self.device)

        # 2. Convert corrupted image to k-space as the input to VarNet
        # y_meas: [B, N_con, Nc, N_k]. We treat Nc=1 and use Cartesian FFT for this basic strategy.
        # [FIX] Guard: only apply FFT if corrupted_complex is in image domain.
        # If data pipeline already provides k-space, skip to avoid double-FFT.
        if corrupted_complex.is_complex():
            y_meas_cartesian = fft2c(corrupted_complex)  # [B, N_con, H, W]
        else:
            # Real-valued input: convert to complex then FFT
            if corrupted_complex.shape[1] == 2:
                corrupted_as_complex = torch.complex(
                    corrupted_complex[:, 0:1], corrupted_complex[:, 1:2]
                )
                y_meas_cartesian = fft2c(corrupted_as_complex)
            else:
                y_meas_cartesian = fft2c(
                    torch.complex(corrupted_complex, torch.zeros_like(corrupted_complex))
                )
        # Flatten spatial dims to conceptualize non-Cartesian N_k for the forward operator
        y_meas = y_meas_cartesian.view(B, target_complex.shape[1], 1, H * W)  # [B, N_con, 1, N_k]

        # 3. The measurement is the twin's masked Cartesian k-space, so the DC operator is
        # mask * fft2c on the same grid (#2380). No field map is passed: arm 02 declares that
        # the network gets no B0 input.
        maps_dict = cartesian_maps(self.simulator.last_undersampling_mask, (H, W))

        return PreparedInputs(
            y_meas,
            {"y_meas": y_meas, "maps_dict": maps_dict},
            {"target_complex": target_complex, "marker_mask": marker_mask},
        )

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        # 4. Execute VarNet K-Cascades
        return Prediction(
            self.generator_model(x=prepared.model_input, **prepared.forward_kwargs)
        )

    def _step_pair(
        self, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
    ) -> LossInputs:
        joint_clean, _ = self.simulator.embedder(prepared.batch_context["target_complex"])
        return LossInputs(pred=prediction.output, target=joint_clean)

    def _compute_metrics_impl(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        epoch: int,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Compute standard metrics."""
        return {}

    def validation_step(self, val_batch: Any, batch_idx: int) -> dict[str, torch.Tensor]:
        """Forward validation pass.

        F3/E22 (2026-05-21 smoke audit): unwrap ``TrainingBatch``
        before passing to ``_compute_losses_impl``. The prior code
        passed the raw ``val_batch`` (a TrainingBatch dataclass) as
        ``target_batch``, which crashed at ``target_batch.shape`` on
        line 79 with ``AttributeError: 'TrainingBatch' object has no
        attribute 'shape'`` across 4 experiments (PMA + JFE-VarNet
        cohort). See TODO/audit/smoke_audit_20260521.md §F3.

        The twin draws its SNR, motion and undersampling mask from the global RNG; the
        draws are pinned to the batch index so every pass scores the same corruption.
        """
        input_batch, target_batch = self._unpack_batch(val_batch)
        target_batch = self._validation_chained_target(target_batch)
        # #1190: calling ``_compute_losses_impl`` directly bypasses the
        # ``_compute_losses`` wrapper that emits the ``model_output`` snapshot,
        # so arm it here. ``snapshot_source("val")`` is the OUTER manager so the
        # phase is still "val" when the emit runs on exit -- without it the
        # record would claim the training data chain.
        with (
            self.snapshot_source("val"),
            self._capture_model_output(
                module=self.generator_model,
                input_batch=input_batch,
                target_batch=target_batch,
                step=batch_idx,
                batch=val_batch,
            ),
            fixed_validation_draws(self.device, batch_idx),
        ):
            # The batch carries the acquired extent, which training hands the twin too.
            out = self._compute_losses_impl(input_batch, target_batch, epoch=0, batch=val_batch)
        # The arms select on ``val_psnr``; grade the reconstruction against the
        # objective's own target (anatomy plus corner fiducials), on magnitudes,
        # through the registry metrics computer (#1774).
        computer = self._get_validation_metrics_computer(self.config)
        computed = computer.compute(
            self._last_prediction.detach().abs(), self._last_target.abs()
        )
        out.update({f"val_{name}": value for name, value in computed.items()})
        return out


__all__ = ["ConcretePMAVarNetStrategy", "cartesian_maps"]
