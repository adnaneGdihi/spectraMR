"""Test-Time Optimization (TTO) Strategy.

Stage 2 of the Virtual Fiducial + HyperMamba motion correction pipeline.
Freezes all network weights and optimizes only the motion trajectory θ̂(t)
to minimize Data Consistency against real M4Raw scanner measurements.

This is a zero-shot approach — no paired ground truth is needed.

Training Loop:
    1. Initialize θ̂ = 0 (no motion assumed)
    2. Generate probe: P_θ̂ = H_θ̂(M)
    3. Forward: x̂ = HyperMambaUNet(y_real, P_θ̂)
    4. DC loss: ||y_real - H_θ̂(x̂)||² + λ_TV ||∇x̂||₁
    5. Backpropagate ∂L/∂θ̂, update only θ̂

Reference:
    Batchelor et al., "Matrix description of general motion correction," MRM 2005.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import HeldOutLevelKind, LifecycleStage
from spectramr.data.batch_types import read_batch_field
from spectramr.data.plane_spec.patch_plan import declared_patch_size
from spectramr.infrastructure.physics.kinematic_forward import KinematicForwardOperator
from spectramr.infrastructure.physics.virtual_fiducial import (
    MotionTrajectory,
    VirtualFiducial,
)
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
    validation_prepared_input,
)
from spectramr.models.capabilities import StrategyCapabilities

logger = logging.getLogger(__name__)


class ConcreteTTOStrategy(BaseTrainingStrategy):
    """Zero-shot Test-Time Optimization strategy for motion correction.

    Freezes the HyperMambaUNet and optimizes only the motion trajectory θ̂(t)
    to invert real patient motion from raw M4Raw scanner data.

    Pattern: follows ConcretePINNSensitivityStrategy (zero-shot per-subject optimization).

    Attributes:
        kinematic_op: Differentiable motion forward operator.
        fiducial: Virtual Fiducial (frozen).
        motion_traj: Learnable motion trajectory (the ONLY optimized parameters).
    """

    @classmethod
    def held_out_level_blocker(cls, config: object, kind: HeldOutLevelKind) -> str | None:
        return (
            f"{cls.__name__} is zero-shot with no ground truth (its validation target is its "
            f"input), so a held-out {kind} level has nothing to be scored against"
        )

    capabilities = StrategyCapabilities(
        paradigm="test_time_optimization",
        # val_psnr here is -10 log10 of the DC loss, not the registered psnr.
        emitted_metrics=frozenset({"max_translation_px", "max_rotation_deg", "val_psnr"}),
        lifecycle_stage=LifecycleStage.ADAPT,
        required_witnesses=("adapt_stage_declares_parent",),
    )

    inference_requires: ClassVar[str | None] = (
        "It optimises motion parameters against the measurement at test time; there is "
        "no single forward to run."
    )

    # #183: the training step never scores train_* metrics; declare none.
    reports_train_metrics = False

    # val_psnr is a DC-loss proxy; no metric transform is ever applied.
    scores_output_transform = False

    # parallel_compat: Owns the motion trajectory and freezes the wrapped generator.
    parallel_compat = frozenset()

    def __init__(
        self,
        env: Any,
        device: torch.device | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize TTO Strategy.

        Args:
            env: TrainingEnvironment from the builder.
            device: Target device.
            **kwargs: Additional kwargs.
        """
        super().__init__(env=env, device=device, **kwargs)
        # No second ``self._setup_strategy_specific_components()``: the base __init__
        # already runs it, and it is not idempotent once it adds optimizer param groups.

    def _setup_strategy_specific_components(self) -> None:
        """Initialize physics operators and freeze network weights."""
        _tto = self.config.training.tto
        if _tto is None:
            raise ValueError(
                "ConcreteTTOStrategy requires a training.tto block; "
                "write the schema defaults out explicitly."
            )
        _ps = declared_patch_size(self.config.data.sampling, "the TTO strategy")
        _is = getattr(self.config.data, "image_size", None)
        if _ps and len(_ps) >= 2:
            img_size = (int(_ps[0]), int(_ps[1]))
        elif _is and len(_is) >= 2:
            img_size = (int(_is[0]), int(_is[1]))
        else:
            img_size = (256, 256)
        num_lines = img_size[0]

        # Physics operators
        self.kinematic_op = KinematicForwardOperator(
            im_size=img_size,
            nufft_backend=self.config.data.nufft_backend,
        ).to(self.device)

        self.fiducial = VirtualFiducial(
            im_size=img_size,
            grid_spacing=16,
            sigma=2.0,
            learnable=False,
        ).to(self.device)

        # Learnable motion trajectory — the ONLY optimized parameters
        self.motion_traj = MotionTrajectory(
            num_readout_lines=num_lines,
            init_mode="zero",
        ).to(self.device)

        # Freeze ALL network weights — only θ̂ is updated
        gen = self.generator_model
        if hasattr(gen, "freeze_backbone"):
            gen.freeze_backbone()
        for param in gen.parameters():
            param.requires_grad = False

        # TTO optimizes ONLY θ̂ (motion_traj); the generator was just frozen
        # above (requires_grad=False). Register motion_traj on the base loop's
        # opt_g and let it step — the frozen generator params are no-ops. The
        # previous self._tto_optimizer was never stepped by the base loop
        # (dead code), so θ̂ never actually trained.
        opt = getattr(self.env, "opt_g", None)
        if opt is not None:
            existing = {p for g in opt.param_groups for p in g["params"]}
            new_params = [p for p in self.motion_traj.parameters() if p not in existing]
            if new_params:
                self._pending_theta_group = new_params
                self._opt_g_for_theta = opt


        self._lambda_tv = _tto.lambda_tv
        self._lambda_dc = _tto.lambda_dc
        self._tto_lr = _tto.learning_rate
        self._tto_steps = _tto.num_steps
        self._max_translation = _tto.max_translation
        self._max_rotation = _tto.max_rotation
        self._scan_key_now: tuple[tuple[str, str], ...] | None = None

        new_params = getattr(self, "_pending_theta_group", None)
        if new_params:
            self._opt_g_for_theta.add_param_group({"params": new_params, "lr": self._tto_lr})
            # opt_g's scheduler predates this group; re-sync base_lrs so scheduler.step() does not
            # raise a zip() length mismatch (smoke audit F7d).
            self._sync_schedulers_after_param_group_addition(self._tto_lr)

        logger.info(
            "[TTO Strategy] Setup complete: im_size=%s, lines=%d, λ_dc=%.3f, λ_tv=%.3f",
            img_size,
            num_lines,
            self._lambda_dc,
            self._lambda_tv,
        )

    @staticmethod
    def _normalized_dc_loss(
        predicted_kspace: torch.Tensor, measured_complex: torch.Tensor
    ) -> torch.Tensor:
        r"""Scale-invariant data-consistency residual.

        Raw scanner k-space has arbitrary scale (M4Raw magnitudes are
        ~1e3+), so the unnormalized :math:`\|y - H_{\hat\theta}(\hat x)\|^2`
        is O(1e3-1e4) and the trajectory optimiser diverges (smoke
        2026-05-25: ``loss_dc=7673`` rising → ``gradient_explosion`` despite
        gradient clipping at norm 5.0). Dividing by the measurement energy
        makes the loss O(1) and scale-invariant — the relative residual is
        the quantity the trajectory :math:`\theta` should minimise
        regardless of the raw k-space scale.
        """
        dc_error = predicted_kspace - measured_complex
        measurement_energy = torch.mean(torch.abs(measured_complex) ** 2).clamp(min=1e-8)
        return torch.mean(torch.abs(dc_error) ** 2) / measurement_energy

    def _compute_losses_impl(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        epoch: int,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Compute TTO losses (DC + TV) optimizing only θ̂.

        Steps:
            1. Get current motion estimate θ̂
            2. Corrupt fiducial with θ̂ → probe image for bridge
            3. Forward through frozen HyperMambaUNet → x̂ (reconstructed image)
            4. Apply forward model H_θ̂(x̂) → predicted k-space
            5. DC loss: ||y_real - H_θ̂(x̂)||²
            6. TV regularization on x̂

        Args:
            input_batch: Real corrupted k-space from scanner [B, C, H, W].
            target_batch: Same as input_batch (no ground truth in TTO).
            epoch: TTO iteration index.
            **kwargs: Additional kwargs.

        Returns:
            Loss dict with 'g_total_loss'.
        """
        self._begin_scan(kwargs.get("batch"), input_batch.shape[0])
        return self._tto_losses(input_batch)

    def _bounded_theta(self, batch_size: int) -> torch.Tensor:
        """The trajectory clamped to the declared ``max_translation`` (px) / ``max_rotation`` (rad)."""
        theta = self.motion_traj(batch_size=batch_size)
        bound = theta.new_tensor([self._max_translation, self._max_translation, self._max_rotation])
        bound = bound.view(1, 3, 1)
        return torch.maximum(torch.minimum(theta, bound), -bound)

    def _begin_scan(self, batch: Any, count: int) -> None:
        """Zero the trajectory (and its optimizer state) whenever the scan changes.

        One ``theta`` serves the whole batch, so a batch must be one (subject, slice) and a
        trajectory never carries another scan's motion.
        """
        subject = read_batch_field(batch, "file_id", "subject_id")
        if subject is None:
            raise ValueError(
                "ConcreteTTOStrategy fits one motion trajectory per scan and needs "
                "batch['subject_id'] (or 'file_id') to know when the scan changes; the loader emitted none."
            )
        slice_idx = read_batch_field(batch, "slice_index", "slice_idx")
        subject = [subject] if isinstance(subject, str) else list(subject)
        if slice_idx is None:
            slices = [None] * len(subject)
        else:
            slices = torch.as_tensor(slice_idx).flatten().tolist()
        key = tuple(dict.fromkeys((str(a), str(b)) for a, b in zip(subject, slices, strict=True)))
        if len(subject) != count or len(key) != 1:
            raise ValueError(
                f"ConcreteTTOStrategy needs one scan per batch (loader.batch_size: 1); got {count} "
                f"images over scans {list(key)}."
            )
        if key == self._scan_key_now:
            return
        self._scan_key_now = key
        with torch.no_grad():
            self.motion_traj.theta.zero_()
        opt = getattr(self.env, "opt_g", None)
        if opt is not None:
            opt.state.pop(self.motion_traj.theta, None)

    def _tto_losses(self, input_batch: torch.Tensor) -> dict[str, torch.Tensor]:
        B = input_batch.shape[0]

        # 1. Current motion estimate
        theta_hat = self._bounded_theta(B)

        # 2. Corrupt fiducial with estimated motion
        fiducial_image = self.fiducial(batch_size=B).to(self.device)
        corrupted_fiducial_kspace = self.kinematic_op(fiducial_image, theta_hat)
        corrupted_fiducial_real = torch.stack(
            [corrupted_fiducial_kspace.real, corrupted_fiducial_kspace.imag],
            dim=1,
        ).squeeze(2)

        # 3. Forward through the (weight-frozen) HyperMambaUNet. The backbone
        # parameters have requires_grad=False, but grads still flow through the
        # theta_hat → fiducial → bridge path, so the forward must NOT be wrapped
        # in torch.no_grad() — otherwise θ̂ would receive no gradient.
        gen = self.generator_model
        pred = gen(
            input_batch,
            corrupted_fiducial=corrupted_fiducial_real,
        )

        # 4. Convert prediction to complex for forward model
        if not torch.is_complex(pred):
            C = pred.shape[1]
            if C >= 2 and C % 2 == 0:
                pred_complex = torch.complex(pred[:, 0::2, :, :], pred[:, 1::2, :, :])
            else:
                pred_complex = pred.to(torch.complex64)
        else:
            pred_complex = pred

        # 5. Apply forward model with estimated motion: H_θ̂(x̂)
        predicted_kspace = self.kinematic_op(pred_complex, theta_hat)

        # Convert input to complex for comparison
        if not torch.is_complex(input_batch):
            C_in = input_batch.shape[1]
            if C_in >= 2 and C_in % 2 == 0:
                measured_complex = torch.complex(
                    input_batch[:, 0::2, :, :], input_batch[:, 1::2, :, :]
                )
            else:
                measured_complex = input_batch.to(torch.complex64)
        else:
            measured_complex = input_batch

        # 6. DC loss: normalized data-consistency residual (see helper).
        loss_dc = self._normalized_dc_loss(predicted_kspace, measured_complex)

        # 7. TV regularization: ||∇x̂||₁
        if pred.shape[-1] > 1 and pred.shape[-2] > 1:
            tv_h = torch.abs(pred[:, :, 1:, :] - pred[:, :, :-1, :]).mean()
            tv_w = torch.abs(pred[:, :, :, 1:] - pred[:, :, :, :-1]).mean()
            loss_tv = tv_h + tv_w
        else:
            loss_tv = torch.tensor(0.0, device=self.device)

        g_total_loss = self._lambda_dc * loss_dc + self._lambda_tv * loss_tv

        # NOTE: do NOT emit ``max_translation`` / ``max_rotation_deg`` here.
        # Those motion diagnostics read ``MotionTrajectory`` properties that are
        # ``.item()``-backed (D2H GPU host-syncs) — building them every gen step
        # in the hot loop violates the training-loop perf rule (no .item() in
        # the loop). They are already reported once per epoch in
        # ``validation_step`` (max_translation_px / max_rotation_deg), which is
        # outside the hot path.
        return {
            "g_total_loss": g_total_loss,
            "loss_dc": loss_dc.detach(),
            "loss_tv": loss_tv.detach(),
        }

    def _fit_scan_trajectory(self, input_data: torch.Tensor) -> None:
        """Test-time fit of a fresh trajectory to this scan: ``num_steps`` Adam steps at ``learning_rate``."""
        with torch.no_grad():
            self.motion_traj.theta.zero_()
        opt = torch.optim.Adam([self.motion_traj.theta], lr=self._tto_lr)
        with torch.enable_grad():
            for _ in range(self._tto_steps):
                opt.zero_grad(set_to_none=True)
                self._tto_losses(input_data)["g_total_loss"].backward()
                opt.step()

    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        batch_data: Any = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """TTO validation: report motion parameters and DC-based metrics.

        Args:
            val_batch: Validation batch.
            batch_data: The loader's batch, forwarded so the snapshot can read
                its normalization markers.
            batch_idx: Batch index.

        Returns:
            Metrics dict including val_psnr proxy.
        """
        val_batch = (input_batch, target_batch)
        batch_idx = kwargs.get("batch_idx", 0)
        # Compute DC loss as a PSNR proxy (lower DC → higher quality)
        if isinstance(val_batch, (list, tuple)):
            input_data = val_batch[0]
        elif isinstance(val_batch, dict):
            input_data = val_batch.get("input", val_batch.get("lr"))
        elif hasattr(val_batch, "input"):
            input_data = val_batch.input
        else:
            input_data = val_batch

        input_data = validation_prepared_input(self, input_data)

        # Handle 5D TorchIO volumes
        if input_data.ndim == 5:
            mid = input_data.shape[-1] // 2
            input_data = input_data[..., mid]

        dc_psnr = 0.0
        with torch.no_grad():
            # #1190: calling ``_compute_losses_impl`` directly bypasses the
            # ``_compute_losses`` wrapper that emits the ``model_output``
            # snapshot, so arm it here. ``snapshot_source("val")`` is the OUTER
            # manager so the phase is still "val" when the emit runs on exit --
            # without it the record would claim the training data chain.
            trained_theta = self.motion_traj.theta.detach().clone()
            self._fit_scan_trajectory(input_data)
            with (
                self.snapshot_source("val"),
                self._capture_model_output(
                    module=self.generator_model,
                    input_batch=input_data,
                    target_batch=input_data,
                    step=batch_idx,
                    batch=batch_data,
                ),
            ):
                losses = self._tto_losses(input_data)
            with torch.no_grad():
                self.motion_traj.theta.copy_(trained_theta)
            # Use negative DC loss as PSNR proxy (monotonically increasing with quality)
            dc_loss = float(losses.get("loss_dc", torch.tensor(1.0)))
            dc_psnr = -10.0 * torch.log10(torch.tensor(dc_loss + 1e-10)).item()

        return {
            "max_translation_px": self.motion_traj.max_translation,
            "max_rotation_deg": self.motion_traj.max_rotation_degrees,
            "val_psnr": dc_psnr,
        }


__all__ = ["ConcreteTTOStrategy"]
