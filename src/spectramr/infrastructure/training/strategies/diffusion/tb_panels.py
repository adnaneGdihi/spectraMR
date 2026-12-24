"""Panel, recorder and on-disk save stages of the validation TensorBoard logging."""

import logging

import torch

from spectramr.core.metrics.scalar_transfer import fuse_to_host


def log_panels(
    self,
    _ensure_4d,
    _feeds_recorder,
    _panels,
    _reduce_to_single_channel,
    cascade_level,
    context,
    images_dict,
    inputs,
    inputs_are_image,
    kspace_to_image,
    logging_config,
    max_images,
    metrics,
    pred_mag,
    recorder,
    sink,
    step,
    target_mag,
    to_magnitude,
):
    # ✅ SSOT: Extract log_difference_images and log_input_images from config schema
    # log_difference_images defaults to True, log_input_images defaults to False
    if _panels and logging_config and logging_config.images.log_difference:
        diff = _ensure_4d(torch.abs(pred_mag - target_mag))
        diff = _reduce_to_single_channel(diff)
        images_dict["val/difference"] = diff[:max_images]

    # ``inputs`` has exactly two consumers -- the ``val/inputs`` panel
    # and the report-case recorder -- and they used to convert it
    # independently, both wrong the same two ways (#1684). Render it
    # ONCE, and only when one of them will actually read it: this whole
    # block sits inside the method-wide ``except``, so an unconditional
    # render would let an inputs-only failure take the predictions,
    # targets and difference panels down with it on arms that never
    # asked for input rendering.
    _wants_input_panel = _panels and bool(logging_config and logging_config.images.log_input)

    # The image branch goes straight to ``to_magnitude``, NOT through
    # ``kspace_to_image(already_image=True)``. That branch's F14 guard
    # exists to second-guess the *predictions* flag, which is re-derived
    # from a tensor comparison after ``_apply_metric_transforms`` -- its
    # own error text says "fix the upstream domain inference". Here the
    # SSOT POSITIVELY determined the dataloader's domain, so there is
    # nothing to second-guess, and F14's shape heuristic cannot tell a
    # 2-channel real-stacked complex *image* from k-space: it would
    # refuse ``sqrt(re^2 + im^2)``, which IS the correct magnitude, and
    # the swallowing ``except`` above would turn that refusal into "no
    # validation images at all". A branch chosen up front by the
    # authoritative flag is not an error path degrading to a default.
    input_mag = None
    if (_wants_input_panel or _feeds_recorder) and inputs is not None:
        input_img = to_magnitude(inputs) if inputs_are_image else kspace_to_image(inputs)
        input_mag = _reduce_to_single_channel(_ensure_4d(input_img))

    if _wants_input_panel and input_mag is not None:
        images_dict["val/inputs"] = input_mag[:max_images]

    if _panels:
        self.logging_service.log_images_batch(images_dict, step, max_images=max_images)

    # Feed the report-case recorder (image-domain magnitudes already on
    # CPU here) — the diffusion override does not call super(), so the
    # seam must be duplicated to avoid an unfed (facade) recorder.
    if _feeds_recorder:
        from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
            feed_report_case_recorder,
        )

        feed_report_case_recorder(
            recorder,
            predictions=pred_mag,
            targets=target_mag,
            inputs=input_mag,
            metrics=metrics,
            step=step,
            sink=sink,
            # Tag the case with its acceleration rung. Cascading
            # validation feeds this seam once per level at the SAME
            # iteration, so without it every rung lands under one
            # ``val_step<N>`` label and per-case analysis silently
            # compares R=2 against R=32 (see ``report_case_id``).
            cascade_level=cascade_level,
            # ...and the rest of the row's identity: acceleration,
            # timestep, heldout flag, contrast, file id. Forwarded
            # verbatim -- this method renders images and has no business
            # interpreting a dataset's vocabulary.
            context=context,
        )

    self.logging_service.log_debug(f"Logged validation images to TensorBoard at step {step}")


def save_images(
    self, batch_idx, cascade_level, is_image_domain, max_images, pred_mag, step, target_mag
):
    # Also save images to filesystem if metrics service available
    # Only save images for the first batch to prevent filling disk (73k+ images issue)
    if batch_idx == 0:
        try:
            # DEBUG: Log before checking metrics_service
            has_metrics_service = hasattr(self, "metrics_service")
            metrics_service_not_none = (
                self.metrics_service is not None if has_metrics_service else False
            )

            self.logging_service.log_info(
                f"[DiffusionValidation] Before save_images: has_metrics_service={has_metrics_service}, "
                f"metrics_service_not_none={metrics_service_not_none}"
            )

            if hasattr(self, "metrics_service") and self.metrics_service is not None:
                epoch = getattr(self, "current_epoch", 0)
                if self.logging_service.logger.isEnabledFor(logging.INFO):
                    p_lo, p_hi, t_lo, t_hi = fuse_to_host(
                        [pred_mag.min(), pred_mag.max(), target_mag.min(), target_mag.max()]
                    )
                    self.logging_service.log_info(
                        f"[DiffusionValidation] Saving images: "
                        f"domain={'image' if is_image_domain else 'kspace'}, "
                        f"pred=[{p_lo:.4f}, {p_hi:.4f}], "
                        f"target=[{t_lo:.4f}, {t_hi:.4f}], "
                        f"pred_shape={list(pred_mag.shape)}, "
                        f"epoch={epoch}, step={step}"
                    )
                # Tag the saved-image prefix with the cascade
                # acceleration level so 2x / 8x / 32x renders are
                # all preserved on disk instead of the worst-case
                # level overwriting earlier writes.
                if cascade_level is not None:
                    level_tag = (
                        f"{cascade_level:.0f}x"
                        if float(cascade_level).is_integer()
                        else f"{cascade_level:g}x"
                    )
                    save_prefix = f"validation_R{level_tag}"
                else:
                    save_prefix = "validation"
                real_paths, fake_paths = self.metrics_service.save_images_batch(
                    real_images=target_mag,
                    fake_images=pred_mag,
                    prefix=save_prefix,
                    epoch=epoch,
                    step=step,
                    max_images=max_images,
                )
                if real_paths or fake_paths:
                    self.logging_service.log_info(
                        f"[DiffusionValidation] Saved {len(real_paths)} real + {len(fake_paths)} fake images"
                    )
                else:
                    # No paths returned likely means save_images=False in config (intended behavior)
                    pass
            else:
                # ✅ FAIL LOUD if metrics_service is expected but not available
                missing_attr = not hasattr(self, "metrics_service")
                if missing_attr:
                    self.logging_service.log_error(
                        "[DiffusionValidation] CRITICAL: metrics_service attribute missing on strategy. "
                        "This indicates a training infrastructure issue - metrics_service must be passed from bootstrap. "
                        "Validation images will NOT be saved."
                    )
                else:
                    self.logging_service.log_error(
                        "[DiffusionValidation] CRITICAL: metrics_service is None on strategy. "
                        "DI resolution failed or bootstrap did not register IMetricsService. "
                        "Validation images will NOT be saved."
                    )
        except Exception as e:
            self.logging_service.log_error(
                f"[DiffusionValidation] CRITICAL: Failed to save validation images: {e}"
            )
            raise

    # Increment step counter (defensive with getattr)
    self.validation_step_count = getattr(self, "validation_step_count", 0) + 1
