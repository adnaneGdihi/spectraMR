"""Phase-contrast reconstruction: undersampled velocity-encoded k-space to images and velocity.

The model (``flow_kt_unrolled``, or the solver of ``classical_recon``) reconstructs
per-encoding complex images from a readout slice of k-space ``[B, C, E, T, H, W]`` with its mask and
coil maps. Velocity is never a network output: it is decoded from the images by the physics,
so it is in m/s by construction. Training is supervised, against reference images
(``image_ref``). A volume carries the readout axis too, ``[B, C, E, T, X, H, W]``
(:mod:`phase_contrast_readout_fold`).

Training scores the images (``phase_contrast_image_nmse``) and the encoded phase
(``phase_contrast_phasor``, wrap- and background-free). Validation reports
per-slice metrics and hands slices to :class:`FlowVolumeAccumulator`, which scores
divergence and mass conservation per subject once a volume is complete.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from spectramr.config.schemas.data.scanner_twin_vessels import lumen_moves
from spectramr.config.schemas.enums import LifecycleStage, Regime, Task
from spectramr.core.flow_masks import velocity_masks
from spectramr.core.metrics.registry import shared_metric
from spectramr.infrastructure.physics.fft_ops import sense_adjoint
from spectramr.infrastructure.physics.signal_models.flow_encoding import encoding_directions
from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.snapshot.session import loader_compressed
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.interfaces.bottleneck import scored_reconstruction
from spectramr.models.losses.registry import create_loss

from . import phase_contrast_readout_fold as fold
from .base import PAST_WARMUP, BaseTrainingStrategy
from .engine import LossInputs, LossTerm, Prediction, PreparedInputs
from .engine.inline_objective import InlineObjectiveMixin
from .engine.terms import Term, shared_parts
from .mixins.solve_report import SolveReportMixin
from .phase_contrast_volume_validation import (
    PROJECTED_SUFFIX,
    FlowVolumeAccumulator,
    velocity_error,
)

_LOSSES = ("phase_contrast_image_nmse", "phase_contrast_phasor")


class PhaseContrastReconStrategy(InlineObjectiveMixin, SolveReportMixin, BaseTrainingStrategy):
    """Supervised reconstruction of phase-contrast cine k-space slices."""

    inference_requires: ClassVar[str | None] = (
        "Its generator requires the sampling mask and coil maps beside the k-space, "
        "which infer does not pass."
    )

    capabilities: ClassVar[StrategyCapabilities] = StrategyCapabilities(
        paradigm="phase_contrast_recon",
        workflows=frozenset({Regime.FLOW}),
        tasks=frozenset({Task.RECONSTRUCTION, Task.PARAMETER_MAPPING}),
        emitted_metrics=frozenset(
            {
                "val_loss",
                "val_image_nmse",
                "val_zf_image_nmse",
                "val_phasor",
                "val_velocity_rmse_roi",
                "val_divergence_normalised",
                "val_mass_conservation",
                "val_velocity_rmse_roi_volume",
                "val_net_flow_error",
                *(
                    f"val_{name}{PROJECTED_SUFFIX}"
                    for name in (
                        "divergence_normalised",
                        "mass_conservation",
                        "velocity_rmse_roi_volume",
                        "net_flow_error",
                    )
                ),
            }
        ),
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )
    inline_losses: ClassVar[frozenset[str] | None] = frozenset(_LOSSES)
    #: Neither train_step nor validation_step runs _prepare_model_input: both feed the input as loaded.
    prepares_model_input: ClassVar[bool] = False
    folds_image_losses: ClassVar[bool | None] = False
    # Validation assembles each subject's volume from consecutive slices; any
    # multi-process backend shards the validation loader and splits volumes.
    parallel_compat = frozenset()

    def _setup_strategy_specific_components(self) -> None:
        self._verify_strategy_config()
        pc = getattr(self.config.data, "phase_contrast", None)
        if pc is None or not pc.enabled:
            raise ValueError(
                "PhaseContrastReconStrategy needs data.phase_contrast.enabled: true "
                "(the encoding scheme it decodes velocity with)."
            )
        self._n_dir = encoding_directions(pc.encoding_scheme)
        defaults = type(pc).model_fields
        inert = [
            f"data.phase_contrast.{name}"
            for name in ("voxel_area", "through_plane_axis", "flux_conservation")
            if getattr(pc, name) != defaults[name].default
        ]
        if inert:
            raise ValueError(
                f"{inert} are read only by phase_contrast_flow; here voxel size and "
                "measurement planes come from the data. Remove them."
            )
        loader = self.config.validation.loader if self.config.validation else None
        if loader is not None and (
            loader.num_batches is not None or loader.num_samples is not None
        ):
            raise ValueError(
                "PhaseContrastReconStrategy scores whole subject volumes, so validation "
                "cannot be capped (validation.loader.num_batches / num_samples). Use "
                "fewer validation subjects instead."
            )
        declared = {name: self._get_loss_weight(name, iteration=PAST_WARMUP) for name in _LOSSES}
        if declared["phase_contrast_image_nmse"] <= 0.0:
            raise ValueError(
                "losses.physics.lambda_phase_contrast_image_nmse must be > 0: the phasor "
                "term alone can be lowered by shrinking the reconstructed image."
            )

        self._loss_fns = {
            "phase_contrast_image_nmse": create_loss("phase_contrast_image_nmse"),
            "phase_contrast_phasor": create_loss("phase_contrast_phasor"),
        }
        projection = self.config.validation.scoring.divergence_projection if self.config.validation else None
        if projection is not None and self._n_dir != 3:
            raise ValueError(
                "validation.scoring.divergence_projection needs all three velocity components, "
                f"and encoding_scheme {pc.encoding_scheme!r} decodes {self._n_dir}; the "
                "divergence of a through-plane field is not defined."
            )
        data = self.config.data
        slices = data.dataset_type == "scanner_twin" and not fold.simulated_slab(data)
        if projection is not None and slices:
            raise ValueError(
                "validation.scoring.divergence_projection needs a volume: declare "
                "data.scanner_twin.phase_contrast.volume; without it the items are single slices."
            )
        self._stride = fold.readout_stride(data)
        self._lumen_moves = lumen_moves(data)
        weight = None if projection is None else projection.weight_mm2
        self._volumes = FlowVolumeAccumulator(weight, moving=self._lumen_moves)

    def declared_metric_keys(self) -> frozenset[str]:
        return frozenset(f"loss_{name}" for name in _LOSSES)

    def _reconstruct(self, batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """``(images, image_ref)``, both complex ``[B, E, T, H, W]``; with a readout axis before
        ``H`` for a volume, of which a training step takes every ``readout_stride``-th position."""
        reference = batch.get("image_ref")
        if reference is None:
            raise ValueError(
                "supervised phase-contrast training needs image_ref on the batch; this "
                "dataset has no fully sampled reference"
            )
        if fold.is_volume(batch):
            if not self.env.generator.training:
                return fold.every_readout(self.env.generator, batch, self._stride), reference
            part = fold.readouts(batch, reference, resolve_loop_iteration(self), self._stride)
            return fold.reconstructed(self.env.generator, part), part["reference"]
        images = self.env.generator(batch.input, batch.mask, batch.coil_maps)
        return images, reference

    def _losses(self, images: torch.Tensor, reference: torch.Tensor) -> dict[str, torch.Tensor]:
        return {name: fn(images, reference) for name, fn in self._loss_fns.items()}

    def train_step(
        self,
        batch: Any,
        epoch: int,
        input_batch: torch.Tensor | None = None,
        target_batch: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Generator step that bypasses the base 4-D batch guards (input is 6-D or 7-D complex)."""
        if not self.generator_model.training:
            self.generator_model.train()

        def g_closure() -> torch.Tensor:
            losses, metrics_tensor = self._compute_losses(None, None, epoch, batch=batch, **kwargs)
            detached = {k: v.detach() if hasattr(v, "detach") else v for k, v in losses.items()}
            self._last_step_metrics = self._handle_anomalies(detached, metrics_tensor, epoch)
            return losses["g_total_loss"]

        return [
            {
                "optimizer": self.env.opt_g,
                "closure": g_closure,
                "model": self.generator_model,
                "name": "generator",
            }
        ]

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        batch = self._resolve_legacy_batch(step.input_batch, step.extras)
        return PreparedInputs(batch.input, batch_context={"batch": batch})

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        images, reference = self._reconstruct(prepared.batch_context["batch"])
        return Prediction(images, intermediates=[reference])

    def _step_pair(
        self, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
    ) -> LossInputs:
        images, reference = prediction.output, prediction.intermediates[0]
        iteration = int(step.extras.get("iteration", 0))
        self._snapshot(prepared.batch_context["batch"], images, reference, step=iteration)
        return LossInputs(pred=images, target=reference)

    def _own_terms(self) -> tuple[LossTerm, ...]:
        part = shared_parts(lambda ctx: self._losses(ctx.graded.pred, ctx.target))
        return tuple(Term(f"loss_{n}", part(n), n) for n in _LOSSES)

    @staticmethod
    def _mid_frame(x: torch.Tensor) -> torch.Tensor:
        """``|x|`` of the reference encoding at the middle frame, and the middle readout position of
        a volume: ``[B, 1, H, W]``."""
        frame = x[:, 0, x.shape[2] // 2]
        return (frame[:, frame.shape[1] // 2] if frame.ndim == 4 else frame).abs()[:, None]

    def _snapshot(
        self, batch: Any, images: torch.Tensor, reference: torch.Tensor, *, step: int
    ) -> None:
        # The loader's k-space is both input_raw and the model's input; the images go
        # in as 4-D mid-frame magnitudes under the model_output tag, so the generic
        # hook does not render [B, E, T, H, W] along the wrong axis (rule 14).
        self.save_debug_snapshot(
            {
                "input_raw": batch.input,
                "input_prepared": batch.input,
                "model_output": self._mid_frame(images),
                "target": self._mid_frame(reference),
            },
            tag="model_output",
            in_kspace_keys={"input_raw", "input_prepared"},
            log_scaled_keys=lambda: loader_compressed(batch, {"input_raw", "input_prepared"}),
            domain_exact=True,
        )

    def validation_step(
        self, input_batch, target_batch, *, batch_data: Any = None, **kwargs
    ) -> dict:
        batch = batch_data
        self.env.generator.eval()
        with torch.no_grad():
            with scored_reconstruction():
                images, reference = self._reconstruct(batch)
            terms = self._losses(images, reference)
            zero_filled = sense_adjoint(
                batch.input, batch.coil_maps[:, :, None, None], batch.mask[:, None]
            )[:, 0]
            err = velocity_error(images, reference, batch.get("venc"))
            masks = velocity_masks(batch.get, err, moving=self._lumen_moves)
            vessel = masks["vessel_mask"][:, None]  # [B, 1, 1 or T, H, W]
            rmse = shared_metric("lumen_velocity_rmse", err.device)(err, vessel)
            truth = batch.get("velocity")
        # Complex images, compared as they are.
        self._observe_condition(
            images, zero_filled, reference, batch, kwargs.get("batch_idx"), maps={}
        )
        fields = {name: batch.get(name) for name in ("vessel_mask", "inlet_mask", "outlet_mask")}
        fields |= {"velocity": None if truth is None else truth + err, "velocity_true": truth}
        if fold.is_volume(batch):
            self._volumes.add(*fold.volume_rows(batch, fields))
        else:
            keys = ("slice_index", "n_slices", "voxel_size_mm")
            self._volumes.add(list(batch.get("subject_id")), *map(batch.get, keys), fields)
        self._last_visual_pred = self._mid_frame(images)
        self._last_visual_target = self._mid_frame(reference)
        nmse = self._loss_fns["phase_contrast_image_nmse"]
        return {
            "val_loss": sum(self._live_loss_weight(n) * terms[n] for n in _LOSSES),
            "val_image_nmse": terms["phase_contrast_image_nmse"],
            "val_zf_image_nmse": nmse(zero_filled, reference),
            "val_phasor": terms["phase_contrast_phasor"],
            "val_velocity_rmse_roi": rmse,
        }

    def reset_validation_metrics(self) -> None:
        super().reset_validation_metrics()
        self._volumes.reset()

    def finalize_validation(self) -> dict[str, float]:
        return {**super().finalize_validation(), **self._volumes.finalize()}


__all__ = ["PhaseContrastReconStrategy", "velocity_error"]
