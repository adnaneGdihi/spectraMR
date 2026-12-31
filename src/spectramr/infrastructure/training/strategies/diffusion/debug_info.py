"""Training-step debug statistics of DiffusionTrainingStrategy."""

import logging

import torch

from spectramr.core.curriculum import DEFAULT_MAX_ITERATIONS
from spectramr.core.metrics.registry import shared_metric
from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.training.strategies.diffusion.metric_merge import (
    unmeasured_change_ratio,
)
from spectramr.models.losses.critic_domain_config import loss_output_domain


def _compute_and_log_debug_info(
    self,
    hr_fakes_for_loss: torch.Tensor,
    target_for_loss: torch.Tensor,
    input_batch: torch.Tensor,
    model_input: torch.Tensor,
    mask: torch.Tensor | None = None,
    acquired: torch.Tensor | None = None,
) -> None:
    """Compute and log debug information for anomaly detection.

    Checks for:
    - Identity collapse (output ≈ input)
    - Target leakage (output ≈ target)
    - Missing degradation (input ≈ target)
    - NaN values

    Args:
        hr_fakes_for_loss: Model prediction.
        target_for_loss: Ground truth (possibly normalized).
        input_batch: Undersampled/noisy input.
        model_input: Processed input to model.
    """
    debug_steps = self.config.logging.snapshots.log_steps
    anomaly_check_interval = self.config.logging.intervals.anomaly_check
    # WS-3 PR-3: read the live iteration from the loop_state seam. The old
    # ``self.env.step`` reads were inert — TrainingEnvironment is frozen, so
    # ``env.step`` was a constant 0, which made ``0 % interval == 0`` fire
    # this debug log every step and pinned the curriculum diagnostic below
    # at stage 0 (always the 2x branch) regardless of real progress.
    current_iter = self.loop_state.iteration
    should_log = self.logging_service.logger.isEnabledFor(logging.INFO) and (
        current_iter in debug_steps or current_iter % anomaly_check_interval == 0
    )
    if not should_log:
        return

    self.logging_service.log_info(f"Step {current_iter}:")

    # Batch all tensor operations before GPU→CPU transfer
    with torch.no_grad():
        # Helper to handle complex tensors
        def get_stats(tensor):
            """Get min, max, mean stats, handling complex tensors by taking magnitude."""
            if torch.is_complex(tensor):
                tensor = tensor.abs()  # Convert complex to real (magnitude)
            # Empty tensor: torch.min/max/mean raise. Debug instrumentation
            # must never kill training — return NaN sentinels and let the
            # caller log them. The real failure (an empty batch reaching
            # the loss) is hard-failed elsewhere with a clearer message.
            if tensor.numel() == 0:
                nan = torch.full((), float("nan"), device=tensor.device, dtype=tensor.dtype)
                return torch.stack([nan, nan, nan])
            return torch.stack([tensor.min(), tensor.max(), tensor.mean()])

        input_stats = get_stats(input_batch)
        target_stats = get_stats(target_for_loss)
        fakes_stats = get_stats(hr_fakes_for_loss)

        all_stats = torch.cat([input_stats, target_stats, fakes_stats]).detach().cpu().numpy()
        input_min, input_max, input_mean = all_stats[0:3]
        target_min, target_max, target_mean = all_stats[3:6]
        fakes_min, fakes_max, fakes_mean = all_stats[6:9]

        # Handle NaN checks for complex tensors
        def has_nan(tensor):
            """Check for NaN in real or complex tensors."""
            if torch.is_complex(tensor):
                return (
                    torch.isnan(tensor.real).any().item() or torch.isnan(tensor.imag).any().item()
                )
            return torch.isnan(tensor).any().item()

        input_has_nan = has_nan(input_batch)
        target_has_nan = has_nan(target_for_loss)
        fakes_has_nan = has_nan(hr_fakes_for_loss)

    self.logging_service.log_info(
        f"  input_batch: shape={input_batch.shape}, min={input_min:.6f}, "
        f"max={input_max:.6f}, mean={input_mean:.6f}, contains_nan={input_has_nan}"
    )
    self.logging_service.log_info(
        f"  target_for_loss: shape={target_for_loss.shape}, min={target_min:.6f}, "
        f"max={target_max:.6f}, mean={target_mean:.6f}, contains_nan={target_has_nan}"
    )
    self.logging_service.log_info(
        f"  hr_fakes_for_loss: shape={hr_fakes_for_loss.shape}, min={fakes_min:.6f}, "
        f"max={fakes_max:.6f}, mean={fakes_mean:.6f}, contains_nan={fakes_has_nan}"
    )

    with torch.no_grad():
        # Align model_input shape/dtype for diff computation
        mi_aligned = model_input
        if torch.is_complex(mi_aligned) and not torch.is_complex(hr_fakes_for_loss):
            mi_aligned = torch.view_as_real(mi_aligned).permute(0, 1, 4, 2, 3).contiguous()
            mi_aligned = mi_aligned.view(
                mi_aligned.shape[0], -1, mi_aligned.shape[-2], mi_aligned.shape[-1]
            )
        elif not torch.is_complex(mi_aligned) and torch.is_complex(hr_fakes_for_loss):
            # Reverse process (unlikely but safe)
            mi_reshaped = mi_aligned.view(
                mi_aligned.shape[0],
                mi_aligned.shape[1] // 2,
                2,
                mi_aligned.shape[-2],
                mi_aligned.shape[-1],
            )
            mi_aligned = torch.view_as_complex(mi_reshaped.permute(0, 1, 3, 4, 2).contiguous())

        # S-map conditioning concatenates maps to model_input, increasing its channel dim.
        # We slice to match the target's channel dimension to compare the actual image data.
        if mi_aligned.shape[1] > hr_fakes_for_loss.shape[1]:
            mi_aligned_sliced = mi_aligned[:, : hr_fakes_for_loss.shape[1]]
        else:
            mi_aligned_sliced = mi_aligned

        # Shape guard: skip diff computation when pred/target shapes don't match
        # (e.g., 3D trellis output [B,1,D,H,W] vs 2D target [B,1,H,W])
        if hr_fakes_for_loss.shape != target_for_loss.shape:
            self.logging_service.log_warning(
                f"  [Debug] Shape mismatch in identity check: "
                f"pred={hr_fakes_for_loss.shape} vs target={target_for_loss.shape}. "
                f"Skipping diff computation."
            )
            pred_target_diff = float("nan")
            pred_input_diff = float("nan")
            input_target_diff = float("nan")
        else:
            mae = shared_metric("mae", hr_fakes_for_loss.device)
            pred_target_diff = mae(*torch.broadcast_tensors(hr_fakes_for_loss, target_for_loss)).item()
            pred_input_diff = mae(*torch.broadcast_tensors(hr_fakes_for_loss, mi_aligned_sliced)).item()
            input_target_diff = mae(*torch.broadcast_tensors(mi_aligned_sliced, target_for_loss)).item()

        self.logging_service.log_debug(
            f"  [Identity Check] pred-target diff={pred_target_diff:.6f}, "
            f"pred-input diff={pred_input_diff:.6f}, input-target diff={input_target_diff:.6f}"
        )

        id_collapse_thresh = self.config.training.identity_collapse_threshold
        if id_collapse_thresh is None:
            id_collapse_thresh = 0.01
        early_step_thresh = self.config.training.early_training_steps
        if early_step_thresh is None:
            early_step_thresh = 500

        # Models declaring ``synthetic_forward_probe_skip = {"identity_collapse"}``
        # (e.g. ``latent_flow``) are near-identity by design, so pred-vs-input is muted.
        _probe_skip = (
            getattr(unwrap_model(self.generator_model), "synthetic_forward_probe_skip", set())
            or set()
        )
        # A k-space filler's measured bins equal x_t by construction, so its collapse is
        # read on the unmeasured acquirable bins instead, and the probe skip does not mute it.
        kspace_filler = (
            torch.is_tensor(mask)
            and mask.dim() == hr_fakes_for_loss.dim()
            and hr_fakes_for_loss.shape == target_for_loss.shape == mi_aligned_sliced.shape
            and loss_output_domain(self.config) == "kspace"
        )
        if kspace_filler and current_iter < early_step_thresh:
            # A filler starts near zero on unmeasured bins (r≈0), so r is read past the window.
            collapse_stat, collapse_label = float("nan"), "unmeasured-bin relative change"
        elif kspace_filler:
            collapse_stat = unmeasured_change_ratio(
                hr_fakes_for_loss, mi_aligned_sliced, target_for_loss, mask, acquired
            ).item()
            collapse_label = "unmeasured-bin relative change"
        else:
            collapse_stat, collapse_label = pred_input_diff, "pred-input diff"
        if collapse_stat < id_collapse_thresh and (
            kspace_filler or "identity_collapse" not in _probe_skip
        ):
            self.logging_service.log_warning(
                f"  ⚠️ IDENTITY COLLAPSE DETECTED: {collapse_label}={collapse_stat:.6f} is too small!"
            )
            self.logging_service.log_warning(
                "     Model is outputting nearly identical to input. Check if timestep embedding is used."
            )
            # F-TIME-DETECT-BROADEN / 2026-05-20 — the previous
            # ``time_embedding`` / ``time_embed`` substring check
            # missed models that wire time-conditioning under
            # different attribute names (e.g. ConsistencyModelGenerator
            # uses ``time_mlp``, DiffusionUNet uses ``_time_embed``).
            # Smoke 20260509 surfaced 30+ false-positive "No
            # time_embedding found" warnings for the consistency
            # model arm even though it DOES condition on t. Broaden
            # the recognition list; the warning now only fires
            # when none of the canonical attribute names is found.
            _TIME_ATTRS = (  # noqa: N806
                "time_embedding",
                "time_embed",
                "time_mlp",
                "t_emb",
                "t_embed",
                "t_proj",
                "_time_embed",
            )
            _inner_gen = unwrap_model(self.generator_model)
            _found = next(
                (attr for attr in _TIME_ATTRS if hasattr(_inner_gen, attr)),
                None,
            )
            if _found is not None:
                self.logging_service.log_warning(
                    f"     Debug: time-conditioning attr '{_found}' "
                    f"exists: {getattr(_inner_gen, _found)}"
                )
            else:
                self.logging_service.log_warning(
                    "     Debug: No known time-conditioning attribute "
                    f"({_TIME_ATTRS}) found in model. Model may not "
                    "support timestep conditioning!"
                )

        if current_iter < early_step_thresh and pred_target_diff < id_collapse_thresh:
            self.logging_service.log_warning(
                f"  ⚠️ POTENTIAL TARGET LEAK: pred-target diff={pred_target_diff:.6f} at early step!"
            )
            self.logging_service.log_warning(
                "     Output is nearly identical to target. Check data pipeline for leak."
            )

        # Compute the curriculum's current maximum timestep to derive the expected
        # mask-removal fraction before firing the "MASK NOT APPLIED" alarm.
        # At timestep t the power-law schedule retains 1/R(t) of k-space:
        #   R(t) = 1 + (R_max - 1) * (t / (T-1))^p   [p=2, R_max=32, T=1000]
        # For t <= 138 (iters < 1620) R <= 1.58x, so input≈target is EXPECTED.
        #
        # Skip the curriculum/acceleration diagnostic for paradigms without
        # an acceleration schedule (e.g. LDM, vanilla Gaussian diffusion in
        # latent space). Stage-2 LDM has no ``config.acceleration`` block
        # because its forward process is plain Gaussian noise injection;
        # forcing this diagnostic to run produced the May 2026 stage-2
        # ``'NoneType' object has no attribute 'max_acceleration'`` crash.
        # acceleration is a declared ``AccelerationConfigSchema | None`` field,
        # so direct access returns None for stage-2 LDM (no acceleration
        # block); the guard below handles None without the documented crash.
        _accel_cfg = self.config.undersampling
        if _accel_cfg is None or not _accel_cfg.max_acceleration:
            return
        # Direct access (SSOT) — matches the curriculum read at L411/416;
        # configs set these at training top-level (extra="allow") and this
        # block only runs when acceleration is present (guarded above).
        _curr_ramp_rate = self.config.training.curriculum_ramp_rate
        _curr_start_t = self.config.training.curriculum_start_timestep
        # Both are ``| None`` and default to None ("no curriculum" per the
        # schema). Same TypeError as sample_timesteps if either is unset —
        # here it is masked only because this block is behind the
        # acceleration guard above, which stage-2 LDM never passes.
        if _curr_start_t is None or _curr_ramp_rate is None:
            _t_max_now = self.num_timesteps - 1
        else:
            _t_max_now = min(
                self.num_timesteps - 1,
                int(_curr_start_t + current_iter * _curr_ramp_rate) - 1,
            )
        _r_max_val = float(_accel_cfg.max_acceleration)

        # Phase 4.2 Curriculum Learning update
        # R=2 up to SHORT_RUN_BYPASS_ITERATIONS, linear interpolation to
        # R=32 at iteration 50000. For short debug runs
        # (max_iterations <= SHORT_RUN_BYPASS_ITERATIONS), skip the cap and use
        # full config R_max so diagnostics and masks are meaningful immediately.
        # ``current_iter`` is the live loop iteration read from the
        # loop_state seam at the top of this method (WS-3 PR-3), superseding
        # the frozen-``env.step`` read that pinned this diagnostic at 0.
        _max_iters = self.config.training.max_iterations or DEFAULT_MAX_ITERATIONS
        _r_max_val_curriculum = self._curriculum_r_max(current_iter, _r_max_val, _max_iters)

        _r_at_tmax = (
            1.0 + (_r_max_val_curriculum - 1.0) * (_t_max_now / max(1, self.num_timesteps - 1)) ** 2
        )
        # Expected minimum diff = (1 - 1/R) * mean_signal; use 1/R as a proxy fraction.
        # Only raise the warning when the current curriculum SHOULD produce >=2x undersampling.
        _mask_applied_threshold = 0.01 if _r_at_tmax >= 2.0 else 0.0002
        if input_target_diff < _mask_applied_threshold:
            self.logging_service.log_warning(
                f"  ⚠️ MASK NOT APPLIED: input-target diff={input_target_diff:.6f} "
                f"< {_mask_applied_threshold:.4f} (curriculum t_max={_t_max_now}, R_max={_r_at_tmax:.2f}x)"
            )
            self.logging_service.log_warning(
                "     model_input ≈ target, degradation is not working!"
            )
