"""Method C: Teacher-Student Latent Distillation Strategy.

The Teacher (Method A: CrossAttentionOracleUNet) uses markers to extract
a perfect degradation token Z_teacher. The blind Student model learns to
predict the same latent from anatomy alone — no markers needed at test time.

Loss:
    L_total = L_recon(student_pred, clean)
            + λ_distill · ||Z_student - Z_teacher.detach()||²
            + λ_marker · L_marker(student_pred, ideal_marker)

All simulator parameters come from ``config.physics.digital_twin`` (SSOT).

Reference:
    Hinton et al., "Distilling the Knowledge in a Neural Network," 2015.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import HeldOutLevelKind, LifecycleStage
from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.builders.network_settings import check_network_settings
from spectramr.infrastructure.checkpointing.restore import weights
from spectramr.infrastructure.distributed.owned_modules import sync_frozen_module
from spectramr.infrastructure.physics.fft_ops import _to_complex
from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.column_report import ColumnsReport
from spectramr.infrastructure.training.strategies.engine import (
    LossTerm,
    Prediction,
    PreparedInputs,
    StepContext,
    StepReporter,
)
from spectramr.infrastructure.training.strategies.engine.inline_objective import (
    InlineObjectiveMixin,
)
from spectramr.infrastructure.training.strategies.engine.terms import Term
from spectramr.infrastructure.training.strategies.listed_loss_build import (
    build_listed_losses,
    composite_recon_terms,
)
from spectramr.infrastructure.training.strategies.loss_folding import declared_loss_weights
from spectramr.infrastructure.training.strategies.mixins.twin_held_out import TwinSeverityLevels
from spectramr.infrastructure.training.strategies.simulator_builder import (
    acquired_kwargs,
    build_simulator_from_config,
    crop_like_twin,
    post_twin_crop_kwargs,
)
from spectramr.infrastructure.training.strategies.validation_rng import fixed_validation_draws
from spectramr.infrastructure.training.utils.metric_views import MetricViews
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.elementary import shared_loss

logger = logging.getLogger(__name__)

# training.distillation.validation_input: whether validation corrupts the target with the twin
# or grades the student on the loaded (really corrupted) input against the loaded reference.
_VALIDATION_INPUTS = frozenset({"digital_twin", "loaded"})

#: The registry name of the class ``_build_teacher`` constructs.
_TEACHER_TYPE = "cross_attention_oracle_unet"


def _build_teacher(config: Any) -> torch.nn.Module:
    from spectramr.models.constructor_filter import declared_constructor_kwargs
    from spectramr.models.generators.cross_attention_oracle import CrossAttentionOracleUNet

    extra = declared_constructor_kwargs(
        CrossAttentionOracleUNet, config.model.model_kwargs or {}, site="distillation:teacher"
    )
    return CrossAttentionOracleUNet(
        in_channels=config.model.in_channels, out_channels=config.model.out_channels, **extra
    )


class ConcreteDistillationStrategy(
    InlineObjectiveMixin, TwinSeverityLevels, BaseTrainingStrategy
):
    """Teacher-Student distillation for marker-free inference.

    Phase 1 in init: loads the frozen Teacher (Method A) from checkpoint.
    Phase 2 in training: Teacher generates Z_teacher from ΔM, Student
    generates Z_student from anatomy only. Latent MSE loss distills
    the physics knowledge.

    The Student is the generator_model from the environment.
    The Teacher is loaded separately from a checkpoint.

    Attributes:
        teacher: Frozen CrossAttentionOracleUNet (or loaded from checkpoint).
        simulator: Digital Twin for generating training pairs (config-driven).
    """

    validation_skips_input_preparation = (
        "the twin corrupts the target; the loaded input is read only when validation_input is declared 'loaded'"
    )

    @classmethod
    def held_out_level_blocker(cls, config: Any, kind: HeldOutLevelKind) -> str | None:
        if kind is HeldOutLevelKind.SEVERITY and cls._resolve_validation_input(config) == "loaded":
            return (
                "training.distillation.validation_input is 'loaded': validation skips the twin, "
                "so there is no simulator to hold at a severity"
            )
        return super().held_out_level_blocker(config, kind)

    capabilities = StrategyCapabilities(
        paradigm="distillation",
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    inference_requires: ClassVar[str | None] = (
        "It simulates its model input from the target with its digital twin (markers, "
        "B0, motion, sampling), so a file handed to infer is not an input it was "
        "trained or validated on."
    )

    @classmethod
    def converts_loader_target(cls, config: object) -> bool:
        """The loss brings a k-space loader target to image domain itself."""
        from spectramr.infrastructure.training.utils.domain_inference import loader_serves_kspace

        return loader_serves_kspace(config)

    # parallel_compat: The teacher is frozen and runs under no_grad, so it needs no reduction,
    # only rank 0's values (sync_frozen_module). The student is the wrapped env generator.
    parallel_compat = frozenset({"replicated"})

    synthesises_model_input: ClassVar[bool] = True

    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset({"l1", "ssim", "hfen", "marker_corruption"})
    #: The reconstruction, marker and latent-distillation terms are inline at their loss-table
    #: weights; every other declared image loss folds onto (student prediction, clean target).
    inline_losses: ClassVar[frozenset[str] | None] = frozenset(
        {"l1", "ssim", "hfen", "marker_corruption", "distill"}
    )
    folds_image_losses: ClassVar[bool | None] = True
    empty_loss_stack_is_design: ClassVar[bool] = True

    def __init__(
        self,
        env: Any,
        device: torch.device | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(env=env, device=device, **kwargs)
        # No second ``self._setup_strategy_specific_components()``: the base __init__
        # already runs it, and it is not idempotent once it adds optimizer param groups.

    def _setup_strategy_specific_components(self) -> None:
        """Initialize Teacher, simulator (from config), and losses."""
        # ── Build simulator from config.physics.digital_twin (SSOT) ──
        self.simulator = build_simulator_from_config(self.config, self.device)

        # ── Losses ──
        built = build_listed_losses(
            self.config.losses, ("l1", "ssim", "hfen", "marker_corruption"), self.device
        )
        self.loss_l1, self.loss_ssim, self.loss_hfen = built["l1"], built["ssim"], built["hfen"]
        self.loss_marker = built["marker_corruption"]

        # The loss-weight table reads the image_losses list and losses.reconstruction.lambda_*;
        # an undeclared term is off, not its schema default.
        self._declared_weights = declared_loss_weights(self.config)
        self._lambda_l1, self._lambda_ssim, self._lambda_hfen, self._lambda_marker = (
            self._declared_weights.get(name, 0.0)
            for name in ("l1", "ssim", "hfen", "marker_corruption")
        )
        self._lambda_distill = self._declared_weights.get("distill", 0.0)
        if not (self._lambda_l1 or self._lambda_ssim or self._lambda_hfen):
            raise ValueError(
                "ConcreteDistillationStrategy needs a declared l1, ssim or hfen weight "
                "(losses.image_losses or losses.reconstruction.lambda_*)."
            )

        # Teacher model: loaded from checkpoint
        self._teacher: torch.nn.Module | None = None
        self._load_teacher()
        self._validation_input = self._resolve_validation_input(self.config)

        logger.info(
            "[DistillationStrategy] λ_distill=%.2f, λ_marker=%.2f, teacher_loaded=%s, "
            "validation_input=%s",
            self._lambda_distill,
            self._lambda_marker,
            self._teacher is not None,
            self._validation_input,
        )

    @staticmethod
    def _resolve_validation_input(config: Any) -> str:
        distillation = config.training.distillation
        value = distillation.validation_input if distillation is not None else "digital_twin"
        if value not in _VALIDATION_INPUTS:
            raise ValueError(
                f"training.distillation.validation_input={value!r}; expected one of "
                f"{sorted(_VALIDATION_INPUTS)}."
            )
        return value

    def _snapshot_context(self) -> dict[str, Any]:
        """Stamp what validation feeds the student into the snapshot provenance."""
        extra = super()._snapshot_context()
        extra["distillation"] = {"validation_input": self._validation_input}
        return extra

    @staticmethod
    def _student_returns_latent(student: torch.nn.Module) -> bool:
        """Whether the student's forward takes ``return_latent``.

        Read on the inner module: a DDP/DP wrapper's forward takes only ``*inputs,
        **kwargs``, so probing it dropped the distillation term without an error.
        """
        inner = unwrap_model(student)
        return hasattr(inner, "forward") and "return_latent" in inner.forward.__code__.co_varnames

    def _load_teacher(self) -> None:
        """Load the frozen teacher from ``training.distillation.teacher_checkpoint``."""
        distillation = self.config.training.distillation
        teacher_path = distillation.teacher_checkpoint if distillation is not None else None
        if not teacher_path:
            # INFO, not WARNING: no-teacher is a supported mode and the distillation loss
            # is simply 0.0; a WARNING trips the smoke audit (F7b).
            logger.info(
                "[DistillationStrategy] No teacher checkpoint configured. Set "
                "training.distillation.teacher_checkpoint to the Method A checkpoint. "
                "Distillation loss will be skipped."
            )
            return
        try:
            teacher = _build_teacher(self.config)
            report = weights(teacher_path, "generator", teacher, policy="overlap")
            check_network_settings(report, self.config.model, model_type=_TEACHER_TYPE)
            teacher.to(self.device)
            teacher.eval()
            for param in teacher.parameters():
                param.requires_grad = False
            sync_frozen_module(teacher)  # "overlap" leaves unmatched tensors rank-seeded
            self._teacher = teacher
            logger.info("[DistillationStrategy] Teacher loaded from %s", teacher_path)
        except Exception as e:
            # A configured teacher that fails to load must not collapse the loss to 0.0
            # and train a plain reconstruction under the distillation label (pitfall #16).
            raise RuntimeError(
                f"[DistillationStrategy] training.distillation.teacher_checkpoint="
                f"'{teacher_path}' was configured but the teacher failed to load ({e}). "
                "Fix the path, or unset it to run without distillation."
            ) from e

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        """The twin's corruption of the clean target; the loaded input is unused."""
        target_complex = _to_complex(step.target_batch)
        # Bring a k-space-delivered target into image domain once. The Digital
        # Twin, the reconstruction loss and the cached visuals are image-domain;
        # without this an svd-coil arm's clean target / REAL reference is raw
        # |k-space| and the FAKE collapses to black (method_c, smoke audit
        # 2026-06-13). The decision is the SSOT needs_ifft_for_visualization, so
        # this is a NO-OP for the rss_image distillation arms (eval_c2/c3/c7,
        # exp_c4) whose dataset already emits a magnitude image.
        target_complex = self._ensure_image_domain_target(target_complex)

        # 1. Digital Twin simulation (expects an image)
        corrupted_image, marker_prior, _ = self.simulator(
            target_complex,
            **acquired_kwargs(step.extras.get("batch"), target_complex),
            **post_twin_crop_kwargs(self),
        )
        target_complex = crop_like_twin(self.simulator, target_complex)

        # 2. Marker residual
        marker_mask = self.simulator.marker_mask.to(self.device)
        corrupted_marker = corrupted_image * marker_mask
        ideal_marker = marker_prior * marker_mask
        marker_residual = torch.cat(
            [
                corrupted_marker.real - ideal_marker.real,
                corrupted_marker.imag - ideal_marker.imag,
            ],
            dim=1,
        )

        # 3. Corrupted input (real-stacked, blind student)
        corrupted_input = torch.cat([corrupted_image.real, corrupted_image.imag], dim=1)

        # 4. Clean target (real-stacked)
        clean_target = torch.cat([target_complex.real, target_complex.imag], dim=1)
        context = {
            "target": clean_target,
            "target_complex": target_complex,
            "marker_mask": marker_mask,
            "marker_prior": marker_prior,
            "marker_residual": marker_residual,
        }
        return PreparedInputs(corrupted_input, batch_context=context)

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        corrupted_input = prepared.model_input
        target_complex = prepared.batch_context["target_complex"]
        marker_residual = prepared.batch_context["marker_residual"]

        # 5. Student forward (blind — no marker)
        student = self.generator_model
        if self._student_returns_latent(student):
            result = student(corrupted_input, return_latent=True)
            if isinstance(result, tuple):
                student_pred, z_student = result
            else:
                student_pred = result
                z_student = None
        else:
            student_pred = student(corrupted_input)
            z_student = None

        # 6. Teacher forward (with marker — frozen)
        z_teacher = None
        if self._teacher is not None:
            with torch.no_grad():
                # Method A trains the teacher on inputs divided by the clean peak.
                peak = target_complex.abs().amax().clamp(min=1e-8)
                _, z_teacher = self._teacher(
                    corrupted_input / peak,
                    marker_residual=marker_residual / peak,
                    return_latent=True,
                )

        latents = [] if z_student is None or z_teacher is None else [z_student, z_teacher]
        return Prediction(student_pred, intermediates=latents)

    def _own_terms(self) -> tuple[LossTerm, ...]:
        """Reconstruction, latent distillation and marker corruption, each logged raw."""
        return (
            *composite_recon_terms(self),
            Term(
                "loss_distill",
                self._distill_loss,
                self._live_or_static_weight("distill", self._lambda_distill),
            ),
            Term(
                "loss_marker",
                self._marker_loss,
                self._live_or_static_weight("marker_corruption", self._lambda_marker),
            ),
        )

    def _distill_loss(self, ctx: StepContext) -> torch.Tensor:
        latents = ctx.prediction.intermediates
        if not latents:  # one of the two latents is unavailable
            return torch.tensor(0.0, device=self.device)
        z_student, z_teacher = latents
        return shared_loss("l2")(z_student, z_teacher.detach())

    def _marker_loss(self, ctx: StepContext) -> torch.Tensor:
        return self.loss_marker(
            ctx.graded.pred,
            ctx.target,
            marker_mask=ctx.prepared.batch_context["marker_mask"],
            ideal_marker=ctx.prepared.batch_context["marker_prior"],
        )

    def _step_reporters(self) -> tuple[StepReporter, ...]:
        return (ColumnsReport(lambda ctx: self._training_view_columns(ctx.graded.pred, ctx.target)),)

    def _training_view_columns(
        self, student_pred: torch.Tensor, clean_target: torch.Tensor
    ) -> dict[str, Any]:
        step = resolve_loop_iteration(self)
        if not (self.generator_model.training and self._training_metrics_due(self.config, step)):
            return {}
        # #183: the real-stacked pair validation_step scores, untransformed, so units match.
        return self._score_training_views(MetricViews(student_pred.detach(), clean_target))

    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Validate the blind student via a real forward pass (no markers).

        The previous implementation called ``_compute_losses_impl(target,
        target)`` — comparing the target to itself — so it returned only loss
        scalars and never an actual reconstruction metric. Early stopping
        monitors ``val_robust_mri_psnr``, which was therefore never emitted
        ("Early Stopping monitor metric ... not found", smoke audit 2026-06-03,
        F7a). This now mirrors the training forward (corrupt the clean target
        via the digital twin, run the student, blind to markers) and computes
        ``val_``-prefixed metrics via the SSOT validation-metrics computer
        (same seam as the VAE strategy), so early stopping resolves the monitor.

        With ``training.distillation.validation_input: loaded`` the twin is skipped: the
        student reads the loaded input scan and is scored against the loaded target.
        """
        loaded = self._validation_input == "loaded"
        if target_batch.ndim == 5:  # volumetric -> mid-slice (as in training)
            mid = target_batch.shape[-1] // 2
            target_batch = target_batch[..., mid]
            if loaded:
                input_batch = input_batch[..., mid]

        with torch.no_grad(), fixed_validation_draws(self.device, kwargs.get("batch_idx")):
            target_complex = _to_complex(target_batch)
            # k-space → image once (see _step_inputs) so the cached visual
            # target and val metrics are image-domain, not |k-space|.
            target_complex = self._ensure_image_domain_target(target_complex)
            if loaded:
                # Real corruption: the loaded scan reaches the student untouched by the twin.
                student_image = self._ensure_image_domain_target(_to_complex(input_batch))
                if student_image.shape == target_complex.shape and torch.allclose(
                    student_image, target_complex
                ):
                    raise RuntimeError(
                        "[DistillationStrategy] validation_input='loaded' but the loaded "
                        "reference equals the loaded input: the loader pairs no clean "
                        "reference, so the score would grade the student against its own "
                        "corrupted input."
                    )
            else:
                student_image, _marker_prior, _ = self.simulator(
                    target_complex,
                    **acquired_kwargs(kwargs.get("batch_data"), target_complex),
                )
            corrupted_input = torch.cat([student_image.real, student_image.imag], dim=1)

            # Blind student forward (no marker), honouring the return_latent API
            student = self.generator_model
            if (
                hasattr(student, "forward")
                and "return_latent" in student.forward.__code__.co_varnames
            ):
                result = student(corrupted_input, return_latent=True)
                student_pred = result[0] if isinstance(result, tuple) else result
            else:
                student_pred = student(corrupted_input)

            # Real-stacked clean target (matches student_pred channel layout)
            clean_target = torch.cat([target_complex.real, target_complex.imag], dim=1)

            # SSOT validation metrics -> val_-prefixed (incl. val_robust_mri_psnr)
            computer = self._get_validation_metrics_computer(self.config)
            computed = computer.compute(student_pred, clean_target)

            # F2 (smoke 2026-06-16): cache image-domain magnitude visuals for the
            # pipeline's image logging (the train.py:2714 override seam ~10 VF
            # siblings already use). Without it, train.py falls back to
            # generator(raw 1-ch input) into a 2-ch conv → raises → swallowed →
            # "visual_samples was never captured" (eval_c2/c3/c7, exp_c4).
            self._last_visual_pred = _to_complex(student_pred).abs().detach().cpu()
            self._last_visual_target = _to_complex(clean_target).abs().detach().cpu()

        return {f"val_{k}": float(v) for k, v in computed.items()}


__all__ = ["ConcreteDistillationStrategy"]
