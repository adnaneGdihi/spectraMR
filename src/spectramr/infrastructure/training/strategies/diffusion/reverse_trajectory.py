"""Reverse-trajectory validation metrics of DiffusionTrainingStrategy."""

from typing import Any

import torch

from spectramr.core.cascading_validation import flatten_band_records


def _reverse_trajectory_metrics(
    self,
    prediction: torch.Tensor,
    target: torch.Tensor,
    timestep_used: int,
) -> dict[str, Any]:
    """What the reverse loop RAN this rung, and optionally how each band scored.

    ``val_reverse_terminal_timestep`` is the lowest timestep the model was
    actually called at. It is not the tail of the schedule: an inert step is
    skipped, and where ``mask(0)`` is all-ones that is always the t=0 step,
    so the rung that IS R=1 is scheduled and never evaluated (#2067). The
    three counters were computed by the sampler and discarded before this,
    which is how the skip stayed invisible.

    The ``val_band_*`` half is gated on
    ``validation.sampling.reveal_attribution`` because it reads the TARGET:
    an oracle diagnostic, never a sampling rule. It costs one mask
    evaluation per scheduled step and no model calls.

    Returns an empty dict when the resolved sampler publishes no record --
    absent is reported by omission rather than as zeros, which would read as
    "the loop ran no steps" (CLAUDE.md #18).
    """
    gen = (
        self.generator_model.module
        if hasattr(self.generator_model, "module")
        else self.generator_model
    )
    stats = getattr(gen, "last_reverse_stats", None)
    if not stats:
        return {}
    out: dict[str, Any] = {
        "val_reverse_effective_steps": float(stats["effective_steps"]),
        "val_reverse_skipped_steps": float(stats["skipped_steps"]),
        "val_reverse_terminal_timestep": (
            None
            if stats["terminal_timestep_called"] is None
            else float(stats["terminal_timestep_called"])
        ),
    }
    # Present only when the loop produced them, so an unchecked run never
    # reads as "zero steps verified".
    if stats.get("integrity_check", "off") != "off":
        out["val_reverse_integrity_steps_verified"] = float(stats["integrity_steps_verified"])
    if stats.get("band_divisor_max") is not None:
        out["val_reverse_band_divisor_max"] = float(stats["band_divisor_max"])
    if stats.get("decay_slope") is not None:
        out["val_reverse_decay_slope"] = float(stats["decay_slope"])
    if stats.get("decay_unfitted") is not None:
        out["val_reverse_decay_unfitted"] = float(stats["decay_unfitted"])
    if stats.get("clip_bind_fraction") is not None:
        out["val_reverse_clip_bind_fraction"] = float(stats["clip_bind_fraction"])
    if stats.get("projection_rejected_steps") is not None:
        out["val_reverse_projection_rejected_steps"] = float(stats["projection_rejected_steps"])
    from spectramr.models.diffusion.reverse_step_telemetry import (
        envelope_bind_fraction,
        step_columns,
    )

    record = stats.get("step_telemetry")
    envelope = None if record is None else envelope_bind_fraction(record)
    if envelope is not None:
        out["val_reverse_envelope_bind_fraction"] = envelope
    if bool(self.config.validation.sampling.reverse_step_telemetry):
        if record is not None:
            out.update(step_columns(record))
        if record is None:
            why = "never reaches the bounded hooks, so no val_rev_s* columns are emitted"
        elif not record["regret"]:
            why = "has no terminal overwrite, so no val_rev_s*_{frozen,regret}_* columns"
        else:
            why = None
        reason = (why, stats.get("reverse_mode"), stats.get("frozen"))
        if why is not None and reason not in self.step_telemetry_omissions_logged:
            self.step_telemetry_omissions_logged = self.step_telemetry_omissions_logged | {reason}
            self.logging_service.log_info(
                f"[ReverseTelemetry] reverse_sampling_mode={reason[1]!r} "
                f"(frozen={reason[2]}) {why}."
            )
    if not bool(self.config.validation.sampling.reveal_attribution):
        return out

    process = getattr(gen, "kspace_process", None)
    schedule = list(stats.get("schedule") or [])
    if process is None or len(schedule) < 2:
        return out
    # Local import: `kspace_process` imports upward into
    # `infrastructure.training.utils.kspace_masks`, so a module-level edge
    # from here back into `models.diffusion` closes a cycle through
    # `strategies/__init__` -- the same shape as the `metrics_mixin` import
    # further down. The layering direction is fine; the initialisation order
    # is not.
    from spectramr.models.diffusion.reveal_attribution import (
        PARTITIONED_REVERSE_MODES,
        attribute_reveal_bands,
    )

    # Two preconditions the partition needs and the sampler does not
    # guarantee. Both are refused at load by ConfigHealthChecker, so
    # reaching either here means a path that bypassed the audit; emitting
    # nothing and saying so beats emitting a plausible number.
    #
    # (1) The reverse mode must write each coefficient once and freeze it.
    # `additive` rewrites the whole plane every step -- and is the
    # constructor default -- so under it there is no "step that wrote this
    # coefficient" to attribute anything to.
    reverse_mode = str(stats.get("reverse_mode") or "")
    if reverse_mode not in PARTITIONED_REVERSE_MODES:
        self.logging_service.log_warning(
            f"[RevealBand] reveal_attribution is on but reverse_sampling_mode="
            f"{reverse_mode!r} does not partition the reveal "
            f"(needs one of {sorted(PARTITIONED_REVERSE_MODES)}); emitting no "
            "val_band_* columns rather than attributing error to steps that "
            "never wrote those bins."
        )
        return out

    # (2) The prediction must be k-space. The band selector is a k-space
    # line mask, so on an image-domain arm it would select image pixels and
    # return a number. The enclosing `validation_step` already resolves this
    # for its L4 gate through the same helper -- one owner, not a second
    # assumption a few hundred lines away.
    from spectramr.infrastructure.training.utils.domain_inference import (
        needs_ifft_for_visualization,
    )

    _needs_ifft, _ = needs_ifft_for_visualization(self.config)
    if not _needs_ifft:
        self.logging_service.log_warning(
            "[RevealBand] reveal_attribution is on but this arm's model "
            "predicts in image space; a k-space band mask cannot select its "
            "coefficients. Emitting no val_band_* columns."
        )
        return out

    shape = (int(prediction.shape[-2]), int(prediction.shape[-1]))
    device = prediction.device
    observed = process.mask_at(timestep_used, shape).to(device)
    # Mirror the loop's keying, or the attribution describes a partition the
    # reverse process never produced: step i reveals mask(schedule[i+1]).
    next_masks = [process.mask_at(t, shape).to(device) for t in schedule[1:]]
    records = attribute_reveal_bands(
        prediction.detach(), target.detach(), next_masks, observed, schedule
    )
    for rec in records:
        self.logging_service.log_debug(
            f"[RevealBand] t={rec['timestep']} step={rec['step']} "
            f"bins={rec['n_bins']} lines={len(rec['lines'])} "
            f"gain={rec['gain_modulus']:.4f} phase={rec['gain_phase_rad']:+.4f} rad"
        )
    out.update(flatten_band_records(records))
    return out
