"""Reporting stage of the training loss pass: snapshots, declared-loss checks and telemetry."""

import logging

from spectramr.core import snapshot_trace
from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.distributed.deepspeed_backend.zero_master import write_to_zero_master
from spectramr.models.blocks.kan_layer import KANLayer

logger = logging.getLogger(__name__)


def report_and_metrics(self, ctx):
    acquired_plane = ctx.acquired_plane
    current_step = ctx.current_step
    hr_fakes_for_loss = ctx.hr_fakes_for_loss
    input_batch = ctx.input_batch
    mask = ctx.mask
    model_input = ctx.model_input
    predicted_output = ctx.predicted_output
    target_for_loss = ctx.target_for_loss
    timesteps = ctx.timesteps
    # ── Model-output TRAINING snapshot (DC-blob diagnostic) ─────────────
    # The legacy snapshot ran in _prepare_diffusion_inputs BEFORE the
    # forward, so it never held the model OUTPUT. Capture the LIVE post-DC
    # (+ pre-DC) reconstruction here at a trained-step cadence
    # (log_interval/10) so a validation-image-SAVE bug can be ruled out and
    # EMA-lag (validation grades the EMA shadow, not these live weights)
    # told apart from a real model failure. Capped by
    # logging.snapshots.max_calls; never let it break training.
    try:
        # Cadence check is INSIDE the guard: this snapshot is purely
        # diagnostic and must never perturb loss computation, even if
        # ``_cached_log_interval`` or the tensors are unexpected (tests/mocks).
        _due_tags = ("model_output_dc",) if snapshot_trace.is_active() else ()
        if _due_tags:
            _dc_snap = self._build_output_snapshot(
                hr_fakes_for_loss,
                predicted_output,
                target_for_loss,
                input_batch,
                mask,
                model_input=model_input,
            )
            for _tag in _due_tags:
                self.save_debug_snapshot(
                    _dc_snap,
                    # Its OWN tag, not "model_output" (#706, one level down).
                    # The budget is per-(run_dir, tag), and the base class's
                    # generic `model_output` emitter fires on EVERY early step
                    # while this one fires every `log_interval // 10` (500 steps
                    # on the kspace_filling cohort). Sharing the tag let the
                    # generic emitter spend all 8 calls by step 8, so this
                    # richer capture -- the only one carrying
                    # `model_output_pre_dc` next to `model_output_post_dc` --
                    # never ran. That pair is what distinguishes "data
                    # consistency never fired" from "the model diverged";
                    # without it the experiment_11 collapse could only be
                    # diagnosed by re-deriving the bound offline.
                    #
                    # It bites whenever the cadence exceeds the budget, i.e.
                    # `intervals.log >= 90`: 421 of the 647 arms under
                    # `inprogress/`, and 57 of the 58 in kspace_filling. Below
                    # that the two interleave and merely halve each other; at
                    # `intervals.log <= 10` the cadence is 1 and this capture
                    # starves the GENERIC one instead. Separate tags remove the
                    # competition in all three regimes rather than retuning it.
                    tag=_tag,
                    in_kspace_keys={
                        "model_output_backbone",
                        "model_output_backbone_projected",
                        "model_output_post_dc",
                        "model_output_pre_dc",
                        "target",
                        "input",
                        "model_input",
                    },
                    # ``model_input`` superposes the measured k-space and the
                    # conditioning half on its channel axis; render each half
                    # separately rather than letting one dominate the other's
                    # dynamic range (the crosshair, #1298/#1327).
                    channel_segments=self._model_input_channel_segments(_dc_snap),
                    # Deferred: the per-sample rung and the mask read are host
                    # syncs, paid only if the budget lets this snapshot write.
                    extra={
                        "timesteps": lambda: timesteps.detach().flatten().tolist(),
                        "realised_acceleration": lambda: self._snapshot_realised_acceleration(
                            mask, acquired_plane
                        ),
                    },
                )
    except Exception as _snap_err:  # pragma: no cover — defensive
        logger.warning(f"model_output snapshot failed: {_snap_err}")

    # Every loss this arm DECLARED must reach the CSV row. The header is built
    # once at startup and the row writer drops unknown keys (``extrasaction=
    # "ignore"``), so a declared loss missing from the dict leaves a blank column
    # for the whole run. The 9-entry list this replaced read only
    # ``losses.reconstruction``, so it covered none of the domain-list arms
    # (#1918, #1919); the owner is now :attr:`_declared_loss_keys`.
    self._ensure_declared_losses_present(self._loss_dict_reuse, iteration=current_step)

    # Also log standard metrics from return dict
    loss_component_keys = [
        k
        for k in self._loss_dict_reuse.keys()  # noqa: SIM118
        if k not in ["g_total_loss", "diffusion"]
    ]
    if loss_component_keys:
        self.logging_service.log_debug(
            f"[Train] Total return dict components: {len(self._loss_dict_reuse)} keys"
        )
    else:
        self.logging_service.log_warning(
            f"[Train] No loss components in return dict! Keys: {list(self._loss_dict_reuse.keys())}"
        )

    # KAN telemetry (gate values per attention branch + trust-map stats
    # from the KAN ADC). Both helpers are no-ops when the generator
    # doesn't expose them. We unwrap DDP/torch.compile wrappers so the
    # lookup works regardless of session-build wrapping.
    gen = getattr(self, "generator_model", None)
    if gen is not None:
        # Through the SSOT, not two hand-rolled hops. This peeled `module`
        # BEFORE `_orig_mod`, the reverse of WRAPPER_ATTRS' order, and knew
        # nothing about FSDP -- so it silently found no telemetry on exactly
        # the wrapped configurations it was written for.
        inner = unwrap_model(gen)
        clip_stats = getattr(inner, "last_clip_stats", None)
        if clip_stats is not None:
            # Device tensors; the loop moves them to the host only at its log interval.
            self._loss_dict_reuse["clip_bind_frac"] = clip_stats[0]
            self._loss_dict_reuse["clip_overshoot_mean"] = clip_stats[1]
        # Read at the log cadence only, as device tensors (#1448).
        from spectramr.infrastructure.training.kan_telemetry import collect_kan_telemetry

        self._loss_dict_reuse.update(
            collect_kan_telemetry(inner, current_step, self._cached_log_interval)
        )
        from spectramr.infrastructure.training.kan_telemetry import (
            collect_grad_norm_telemetry,
        )

        self._loss_dict_reuse.update(
            collect_grad_norm_telemetry(
                getattr(getattr(self, "step_executor", None), "amp_policy", None),
                current_step,
                self._cached_log_interval,
            )
        )

        # KAN grid extension (plan §9 risk #1): collect samples through the
        # first 10K iterations and re-fit the spline knots every 2K. Arming
        # is a STATE, not an edge -- gating it on `current_step == 1` left
        # every resumed segment collecting nothing, so each update ran on an
        # empty buffer, returned 0 and reported nothing.
        if hasattr(inner, "set_kan_sample_collection") and hasattr(inner, "update_kan_grids"):
            kan_warmup_iters = 10000
            kan_update_every = 2000
            if 0 < current_step <= kan_warmup_iters and not getattr(
                self, "_kan_collection_armed", False
            ):
                inner.set_kan_sample_collection(True)
                self._kan_collection_armed = True
            if (
                current_step <= kan_warmup_iters
                and current_step > 0
                and current_step % kan_update_every == 0
            ):
                n_updated = inner.update_kan_grids()
                if n_updated > 0:
                    # Without this, ZeRO restores the pre-refit coefficients at the next step.
                    write_to_zero_master(
                        m.spline_weight for m in inner.modules() if isinstance(m, KANLayer)
                    )
                    self.logging_service.log_info(
                        f"[KAN] Grid extension at iter {current_step}: updated {n_updated} layers"
                    )
            elif current_step > kan_warmup_iters and getattr(self, "_kan_collection_armed", False):
                inner.set_kan_sample_collection(False)
                self._kan_collection_armed = False
                self.logging_service.log_info(
                    "[KAN] Grid-extension warm-up complete; disabling sample collection"
                )
