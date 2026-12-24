"""Input-dependence gate and cascade prediction helpers of DiffusionTrainingStrategy."""

from typing import Any

import torch

from spectramr.infrastructure.training.loop_state import resolve_loop_iteration


def _validation_loss(
    self,
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    prediction: torch.Tensor | None,
    batch_context: dict[str, Any],
    batch_data: Any,
) -> torch.Tensor:
    """The training computer's own diffusion term, at its resolved weight, on the prediction in hand."""
    timesteps = batch_context.get("timesteps")
    if prediction is None or timesteps is None:
        return NotImplemented
    return self.loss_computer.compute_forward_loss(
        prediction, target_batch, timesteps, iteration=resolve_loop_iteration(self)
    ).total


def _apply_input_dependence_gate(
    self,
    all_metrics: dict[str, float],
    cascade_predictions: list[torch.Tensor],
    cascading_levels: list[int],
) -> None:
    """L4 measurement-independence (DC-blob) gate.

    Catches the measurement-independent DC blob: an output that is a
    ~fixed (DC-dominated) constant regardless of the acceleration.
    Prefers the per-pixel structural spread across the cascade (the
    per-level predictions captured during the validation loop); falls
    back to the already-stamped ``val_pred_mean_<R>x`` scalars. No extra
    forward pass. ``validation.input_dependence_tol = None`` disables the
    gate entirely (no keys stamped).

    Stamps ``val_input_dependence`` (the spread) and
    ``val_measurement_collapse`` (1.0 when collapsed, else 0.0) into
    ``all_metrics`` so they flow to the CSV / early-stopping /
    provenance, and logs a warning on collapse so the strict smoke audit
    (warnings exit 2) trips.

    Args:
        all_metrics: The per-level metric dict (mutated in place).
        cascade_predictions: Per-level prediction tensors captured during
            the cascade loop (preferred, per-pixel path).
        cascading_levels: The acceleration levels evaluated (for the
            scalar ``val_pred_mean_<R>x`` fallback and logging).
    """
    tol = self.config.validation.gates.input_dependence_tol
    if tol is None:
        # Deliberately disabled by config — not a skip, and stamping a
        # "skipped" column here would make every arm that turned the gate off
        # look degraded.
        return

    # Local import: keep the core.metrics package walk-discovery off the
    # strategy import path to avoid any init-time cycle.
    from spectramr.core.metrics import get_metric

    metric = get_metric("input_dependence_spread")
    gate_kwargs: dict[str, Any] = {}
    if len(cascade_predictions) >= 2:
        gate_kwargs["cascade_predictions"] = cascade_predictions
    else:
        means = [
            all_metrics[f"val_pred_mean_{accel}x"]
            for accel in cascading_levels
            if f"val_pred_mean_{accel}x" in all_metrics
        ]
        if len(means) >= 2:
            gate_kwargs["cascade_pred_means"] = means

    if not gate_kwargs:
        # The gate is ENABLED but had fewer than two comparable levels to
        # measure across — which is exactly what a cascade that lost a rung
        # produces. Returning silently made an un-run DC-blob gate look
        # identical to one that ran and passed (#1303, pitfall #16).
        all_metrics["val_input_dependence_skipped"] = 1.0
        self.logging_service.log_warning(
            "[L4 input-dependence gate] enabled but not evaluated: fewer than "
            "two cascade levels were available to compare. The DC-blob check "
            "did NOT run for this validation."
        )
        return
    all_metrics["val_input_dependence_skipped"] = 0.0

    spread = float(metric(None, None, **gate_kwargs))
    all_metrics["val_input_dependence"] = spread
    collapsed = spread < tol
    all_metrics["val_measurement_collapse"] = 1.0 if collapsed else 0.0
    if collapsed:
        self.logging_service.log_warning(
            "[L4 input-dependence gate] output is measurement-INDEPENDENT: "
            f"spread {spread:.2e} < tol {tol:.2e} across "
            f"R={cascading_levels}. The model is emitting a ~fixed "
            "(DC-dominated) output regardless of acceleration — the DC-blob "
            "collapse."
        )


def _cascade_prediction_image(
    self, prediction: torch.Tensor, needs_ifft: bool, *, decompress: bool = False
) -> torch.Tensor:
    """Convert a cascade prediction to a single-channel RSS magnitude IMAGE
    for the L4 input-dependence gate.

    The DC blob is an IMAGE-domain phenomenon: the network can vary its
    high-frequency k-space (so a *k-space* spread looks healthy) while the
    image-dominating low frequencies stay nearly constant across the
    acceleration cascade. Measuring the gate on the iFFT'd RSS magnitude
    closes that blind spot. ``needs_ifft`` mirrors the metrics/
    visualization domain decision (``needs_ifft_for_visualization``) so the
    gate sees the same image the PSNR + saved PNG use.

    Args:
        prediction: The raw model prediction for one cascade level —
            k-space ``[B, 2*coils, H, W]`` (real-stacked) or complex, or an
            already-image tensor when ``needs_ifft`` is False.
        needs_ifft: True when ``prediction`` is k-space (apply a centered
            iFFT via the physics SSOT); False when it is already an image.
        decompress: Undo ``log1p`` compression before the iFFT. The caller
            passes the decision taken on the target, as the metrics do, so a
            prediction is never judged on its own magnitude.

    Returns:
        ``[B, 1, H, W]`` real RSS magnitude image.
    """
    from spectramr.data.normalization.kspace_log import decompress_kspace_log
    from spectramr.infrastructure.physics.fft_ops import ifft2c

    x = prediction
    if needs_ifft:
        if decompress:
            x = decompress_kspace_log(x, channel_dim=1)
        if not torch.is_complex(x) and x.ndim == 4 and x.shape[1] % 2 == 0:
            b, c, h, w = x.shape
            x = torch.view_as_complex(
                x.permute(0, 2, 3, 1).contiguous().view(b, h, w, c // 2, 2)
            ).permute(0, 3, 1, 2)
        elif not torch.is_complex(x):
            x = torch.complex(x, torch.zeros_like(x))
        x = ifft2c(x)
    mag = x.abs()
    return torch.sqrt((mag**2).sum(dim=1, keepdim=True) + 1e-12)
