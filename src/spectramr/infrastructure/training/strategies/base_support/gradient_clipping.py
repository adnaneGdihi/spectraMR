"""Gradient clipping and its logging; bound into ``BaseTrainingStrategy``."""

from __future__ import annotations

import torch


def _get_gradient_clipping_config(self) -> tuple[float, bool]:
    """Extract gradient clipping configuration.

    Returns:
        (clip_value, enable_clipping) tuple
    """
    opt_config = self.config.optimization
    clip_value = (
        opt_config.gradient.clip.value if opt_config.gradient.clip.value is not None else 1.0
    )
    enable_clip = opt_config.gradient.clip.enabled
    return clip_value, enable_clip


def _get_gradient_logging_config(self) -> tuple[bool, int]:
    """Extract gradient logging configuration.

    Returns:
        (should_log_gradients, log_interval) tuple
    """
    log_config = self.config.logging
    return log_config.log_gradients, log_config.intervals.log


def _compute_gradient_norm(
    self, model: torch.nn.Module, enable_clip: bool, clip_value: float
) -> torch.Tensor:
    """Compute and optionally clip gradient norm.

    Returns the norm as a **device tensor**, deliberately unmaterialised.
    ``float(total_norm)`` is a host synchronise, and this runs once per
    optimiser step: a Scalene profile of experiment_11_attention_none
    charged it 4.64 % of the run (~43 s over 150 steps) while no production
    caller reads the value — ``amp_policy.backward_and_step`` and
    ``step_executor`` both invoke the clip hook as a bare statement. The
    caller decides when a host copy is actually owed; see
    :meth:`_clip_and_log_gradients`.

    Args:
        model: PyTorch model
        enable_clip: Whether to actually clip gradients
        clip_value: Maximum gradient norm

    Returns:
        Total gradient norm, on the parameters' device.
    """
    from spectramr.infrastructure.distributed.grad_norm import clip_grad_norm_global_

    max_norm = clip_value if enable_clip else float("inf")
    return clip_grad_norm_global_(model, max_norm)


def _check_and_log_gradient_anomalies(
    self,
    total_norm: float,
    model_name: str,
    epoch: int,
    enable_clip: bool,
    clip_value: float,
    should_log: bool,
    check_anomalies: bool,
) -> None:
    """Check for gradient anomalies and log warnings.

    Args:
        total_norm: Total gradient norm
        model_name: Name of the model for logging
        epoch: Current epoch
        enable_clip: Whether gradient clipping is enabled
        clip_value: Gradient clipping threshold
        should_log: Whether logging is enabled
        check_anomalies: Whether to check for anomalies
    """
    if not hasattr(self, "logging_service"):
        return

    GRADIENT_EXPLOSION_THRESHOLD = 1000.0  # noqa: N806
    GRADIENT_VANISHING_THRESHOLD = 1e-7  # noqa: N806

    # Check for gradient explosion
    # F-GRADEXPLODE-HINT / 2026-05-20 — point out whether clipping
    # will catch this. A 1596 gradient at iter-0 is alarming when
    # clipping is disabled (training will diverge) but benign when
    # the YAML sets ``optimization.gradient.clip.enabled=true``
    # with ``gradient_clip_value≤1`` (the clip silently rescales to
    # 1 before the optimizer step). The smoke-time warning was
    # noisy because both cases logged the same message.
    if total_norm > GRADIENT_EXPLOSION_THRESHOLD:
        clipping_active = (
            enable_clip and clip_value > 0 and clip_value < GRADIENT_EXPLOSION_THRESHOLD
        )
        if clipping_active:
            hint = (
                f" — clipping active ({clip_value:g}); "
                f"this is being rescaled before the optimizer step."
            )
        else:
            hint = (
                " — clipping is DISABLED or set above the explosion "
                "threshold; training will likely diverge. Set "
                "``optimization.gradient.clip.enabled: true`` and "
                "``optimization.gradient.clip.value: 1.0`` in the YAML."
            )
        # F-GRADEXPLODE-RATELIMIT / 2026-05-20 — `rectified_flow` and
        # `stable_diffusion_adapter` produced 10+ per-step explosion
        # warnings in smoke 20260519 even though clipping was on and
        # rescaling them. When clipping IS active the warning is
        # informational and per-step repetition is pure noise.
        # Rate-limit to one notice per strategy instance for the
        # clipping-active case; the clipping-disabled case still
        # fires every step (because there IS no protection and the
        # user needs to act).
        if clipping_active:
            if getattr(self, "_warned_grad_explode_under_clip", False):
                return
            self._warned_grad_explode_under_clip = True
        self.logging_service.log_warning(
            f"GRADIENT EXPLOSION DETECTED in {model_name}: total_norm={total_norm:.4f}{hint}",
            model_type=self.env.model_type,
            epoch=epoch,
        )

    # Check for vanishing gradients
    if total_norm > 0 and total_norm < GRADIENT_VANISHING_THRESHOLD and check_anomalies:
        self.logging_service.log_warning(
            f"VANISHING GRADIENTS DETECTED in {model_name}: total_norm={total_norm:.10f}",
            model_type=self.env.model_type,
            epoch=epoch,
        )

    # Log clipping event
    if enable_clip and total_norm > clip_value:  # noqa: SIM102
        if should_log or check_anomalies:
            self.logging_service.log_info(
                f"Gradient clipping triggered for {model_name}: norm {total_norm:.4f} -> {clip_value:.4f}",
                model_type=self.env.model_type,
                epoch=epoch,
            )

    # Log general gradient stats
    if should_log:
        self.logging_service.log_info(
            f"Gradient norms for {model_name}: total={total_norm:.4f}",
            model_type=self.env.model_type,
            epoch=epoch,
        )


def _clip_and_log_gradients(
    self,
    model: torch.nn.Module,
    epoch: int,
    step: int,
    model_name: str = "model",
) -> float | None:
    """Clip gradients and log statistics/anomalies.

    Refactored for clarity: delegates to helper methods for config extraction,
    gradient computation, and anomaly logging.

    Returns:
        The gradient norm when it was actually materialised, or ``None`` when
        this step deliberately skipped the host copy. It used to return
        ``0.0`` there, which is a VALID gradient norm -- the sentinel and a
        genuinely vanished gradient were the same value, and the ``-> float``
        annotation said the number always meant something. No caller reads
        the result today (``step_executor`` calls it as a bare statement,
        ``training_loop`` passes it through as ``clip_and_log_fn``, and the
        federated DP override just forwards it), so this narrows the contract
        to the truth before someone starts logging it.
    """
    # Extract configuration
    clip_value, enable_clip = self._get_gradient_clipping_config()
    log_gradients, log_interval = self._get_gradient_logging_config()

    should_log = log_gradients and (step % log_interval == 0)
    check_anomalies = step % 100 == 0

    # Compute gradient norm (with optional clipping)
    if enable_clip or should_log or check_anomalies:
        norm_tensor = self._compute_gradient_norm(model, enable_clip, clip_value)
    else:
        # Nothing to clip and nothing to log: no norm was computed, so there
        # is no number to report (see the Returns note above).
        return None

    # Materialise only when a warning could actually be emitted, because
    # ``float()`` on a CUDA tensor blocks until the queue drains.
    #
    # Every step that gets here without one of these flags did so because
    # ``enable_clip`` is set, i.e. the norm was computed to CLIP with, and
    # the clip is already done — the host copy would serve only
    # ``_check_and_log_gradient_anomalies``. Deferring it moves the
    # explosion check from every step to the existing ``check_anomalies``
    # cadence; with clipping active that warning is rate-limited to once
    # per strategy instance (``_warned_grad_explode_under_clip``) anyway, so
    # what is lost is latency on a once-per-run notice. With clipping OFF
    # nothing changes: that path only reaches here on a log/anomaly step,
    # having returned 0.0 above otherwise.
    if not (should_log or check_anomalies):
        # The norm exists as a device tensor but was deliberately not
        # materialised; reporting 0.0 would claim a measurement never taken.
        return None

    total_norm = float(norm_tensor)

    # Check for anomalies and log results
    self._check_and_log_gradient_anomalies(
        total_norm=total_norm,
        model_name=model_name,
        epoch=epoch,
        enable_clip=enable_clip,
        clip_value=clip_value,
        should_log=should_log,
        check_anomalies=check_anomalies,
    )

    return total_norm
