"""Draining the asynchronous validation-image writer."""

import logging
from typing import Any

import torch

from spectramr.infrastructure.distributed.distributed_training import RankUtility
from spectramr.pipelines.training.validation.render import (
    _ensure_4d,
    _kspace_to_image,
    _percentile_window,
    _slices_to_show,
    _to_magnitude,
)

logger = logging.getLogger(__name__)


def _drain_validation_images(metrics_service: Any, logging_service: Any) -> None:
    """Finish queued validation PNG writes and stop the writer thread.

    A write error only costs a picture (the previous synchronous path logged
    and continued), so it is reported rather than raised.
    """
    shutdown = getattr(metrics_service, "shutdown_image_writer", None)
    if not callable(shutdown):
        return
    try:
        shutdown()
    except Exception as exc:
        logging_service.log_warning(f"Validation image save failed: {exc}")


def log_validation_images(
    vp, strategy, iteration, epoch, logging_service, metrics_service, tb_writer, visual_samples
):
    capture_images = vp.capture_images
    logging_config = vp.logging_config
    max_images_per_batch = vp.max_images_per_batch
    log_difference_images = vp.log_difference_images
    log_input_images = vp.log_input_images
    save_validation_images = vp.save_validation_images

    if capture_images and visual_samples and logging_config is not None:
        preds, targets, inputs = visual_samples
        # Distribution-head strategies (e.g. HeteroscedasticULF's [mean, logvar])
        # reduce the captured prediction to its point estimate so preds is not
        # RSS-blended into sqrt(mean^2 + logvar^2) by _to_magnitude below
        # (issue #371). MetricsMixin._prediction_for_visualization defaults to
        # identity, so non-distribution strategies are unaffected.
        _reduce_vis = getattr(strategy, "_prediction_for_visualization", None)
        if callable(_reduce_vis):
            preds = _reduce_vis(preds)
        logger.info(
            f"[ImageLogging] Visual samples shapes: preds={preds.shape}, targets={targets.shape}, inputs={inputs.shape}"
        )

        # If _last_visual_pred was used, visuals are already image-domain
        # magnitude — skip all IFFT logic to avoid corrupting them.
        _visuals_from_strategy = (
            getattr(strategy, "_last_visual_pred", None) is not None
            and getattr(strategy, "_last_visual_target", None) is not None
        )

        # Detect whether data needs IFFT before visualization.
        # Uses the authoritative domain inference utility (SSOT).
        # See docs/DOMAIN_HANDLING_RULES.md, Rules 1-4.
        from spectramr.infrastructure.training.utils.domain_inference import (
            needs_ifft_for_visualization,
        )

        _needs_ifft_preds = False
        _needs_ifft_targets = False
        _is_image_domain = True
        if hasattr(strategy, "config"):
            cfg = strategy.config
            _needs_ifft_preds, _needs_ifft_targets = needs_ifft_for_visualization(cfg)
            _is_image_domain = not _needs_ifft_preds

        logger.info(
            f"[ImageLogging] Domain detection (domain_inference SSOT): "
            f"is_image_domain={_is_image_domain}, "
            f"needs_ifft_preds={_needs_ifft_preds}, needs_ifft_targets={_needs_ifft_targets}"
        )

        if _visuals_from_strategy:
            # Strategy already provided image-domain magnitude tensors
            pred_img = preds
            target_img = targets
            logger.info(
                "[ImageLogging] Using strategy-cached visuals (already image-domain magnitude)"
            )
        elif _needs_ifft_preds and _needs_ifft_targets:
            pred_img = _kspace_to_image(preds)
            target_img = _kspace_to_image(targets)
        elif _needs_ifft_preds:
            pred_img = _kspace_to_image(preds)
            target_img = targets
        elif _needs_ifft_targets:
            pred_img = preds
            target_img = _kspace_to_image(targets)
        else:
            pred_img = preds
            target_img = targets
        logger.info(f"[ImageLogging] After domain conversion: pred_img.shape={pred_img.shape}")
        logger.info(f"[ImageLogging] After domain conversion: target_img.shape={target_img.shape}")

        pred_mag = _to_magnitude(pred_img)
        logger.info(f"[ImageLogging] After _to_magnitude: pred_mag.shape={pred_mag.shape}")

        pred_mag = _ensure_4d(pred_mag)
        logger.info(
            f"[ImageLogging] After _ensure_4d: pred_mag.shape={pred_mag.shape}, dim={pred_mag.ndim}"
        )

        target_mag = _to_magnitude(target_img)
        target_mag = _ensure_4d(target_mag)
        logger.info(
            f"[ImageLogging] After _ensure_4d: target_mag.shape={target_mag.shape}, dim={target_mag.ndim}"
        )

        n_rows = target_mag.shape[0]
        # A slab model's rows are not the target's slices.
        same_rows = pred_mag.shape[0] == n_rows
        shown = _slices_to_show(target_mag, max_images_per_batch) if same_rows else slice(None)
        pred_mag, target_mag = pred_mag[shown], target_mag[shown]

        images_dict = {
            "val/predictions": pred_mag[:max_images_per_batch],
            "val/targets": target_mag[:max_images_per_batch],
        }

        logger.info(
            f"[ImageLogging] images_dict shapes: val/predictions={images_dict['val/predictions'].shape}, val/targets={images_dict['val/targets'].shape}"
        )

        # Per-sample percentile windowing to [0, 1] for TensorBoard/disk.
        # SSOT: module-level ``_percentile_window`` (unit-tested).
        _normalize_for_tb = _percentile_window

        # Apply normalization for TensorBoard
        images_dict_normalized = {}
        for tag, tensor in images_dict.items():
            images_dict_normalized[tag] = _normalize_for_tb(tensor)
        images_dict = images_dict_normalized

        # ✅ SSOT: Use config flags for conditional image logging
        if log_difference_images:
            # Handle resolution mismatch between predictions and targets (e.g. n_downsample)
            if pred_mag.shape[2:] != target_mag.shape[2:]:
                import torch.nn.functional as F

                pred_mag = F.interpolate(
                    pred_mag,
                    size=target_mag.shape[2:],
                    mode="bilinear",
                    align_corners=False,
                )

            # Slab-to-volume models (e.g. ``slat_vae_slab_to_volume``)
            # emit N×slabs predictions per N target volumes, so batch  # noqa: RUF003
            # dims diverge by a small integer factor. Clamp both to
            # the smaller dim before differencing — the diff visual is
            # only used for the first ``max_images_per_batch`` samples
            # anyway.
            if pred_mag.shape[0] != target_mag.shape[0]:
                n_diff = min(pred_mag.shape[0], target_mag.shape[0], max_images_per_batch)
                pred_mag = pred_mag[:n_diff]
                target_mag = target_mag[:n_diff]

            diff = _ensure_4d(torch.abs(pred_mag - target_mag))
            images_dict["val/difference"] = diff[:max_images_per_batch]

        if log_input_images:
            # Multi-contrast inputs (e.g. cross-contrast cold diffusion
            # with [T1||target] concatenated along the coil axis): the
            # raw input tensor mixes a fully-sampled prior contrast with
            # an undersampled target contrast. RSS-combining all
            # channels here drowns the target's aliasing in the prior's
            # clean energy → the rendered "input" looks unaccelerated.
            # When
            # ``data.domain.target_channels`` is set and the input channel
            # count is a multiple of it, slice to the LAST
            # ``target_channels`` (the target contrast) before IFFT.
            inputs_for_vis = inputs
            _target_ch = None
            if hasattr(strategy, "config"):
                _data_cfg = getattr(strategy.config, "data", None)
                if _data_cfg is not None:
                    _target_ch = _data_cfg.domain.target_channels
            if (
                _target_ch is not None
                and inputs_for_vis.dim() >= 4
                and inputs_for_vis.shape[1] > _target_ch
                and inputs_for_vis.shape[1] % _target_ch == 0
            ):
                inputs_for_vis = inputs_for_vis[:, -_target_ch:]
            if _is_image_domain and not _needs_ifft_targets:
                input_img = inputs_for_vis
            else:
                input_img = _kspace_to_image(inputs_for_vis)
            input_mag = _ensure_4d(_to_magnitude(input_img))
            if input_mag.shape[0] == n_rows:
                input_mag = input_mag[shown]
            images_dict["val/inputs"] = input_mag[:max_images_per_batch]

        # ✅ SSOT: Log to TensorBoard if available
        if tb_writer and logging_config.images.log_validation:
            tb_writer.images(images_dict, iteration)
            tb_writer.flush()

        # ✅ SSOT: Save to disk if config.logging.save_validation_images enabled.
        # DDP: only rank 0 writes images (the val set is sharded across ranks
        # and all write to the same dir, so otherwise they race / overwrite).
        if metrics_service is not None and save_validation_images and RankUtility.is_main_rank():
            try:
                # Denormalize predictions and targets to consistent [0, 1] range before saving
                # Predictions from generator are in [-1, 1], targets from data are in raw range
                # Both need to be normalized to [0, 1] for proper visualization

                # Normalize using the robust TensorBoard normalization function
                pred_mag_normalized = _normalize_for_tb(pred_mag).clamp(0.0, 1.0)
                target_mag_normalized = _normalize_for_tb(target_mag).clamp(0.0, 1.0)

                logger.info(
                    f"[ImageLoggingNormalization] pred_mag range before norm: "
                    f"[{pred_mag.min():.4f}, {pred_mag.max():.4f}] -> after: "
                    f"[{pred_mag_normalized.min():.4f}, {pred_mag_normalized.max():.4f}]"
                )
                logger.info(
                    f"[ImageLoggingNormalization] target_mag range before norm: "
                    f"[{target_mag.min():.4f}, {target_mag.max():.4f}] -> after: "
                    f"[{target_mag_normalized.min():.4f}, {target_mag_normalized.max():.4f}]"
                )

                metrics_service.save_images_batch(
                    real_images=target_mag_normalized,
                    fake_images=pred_mag_normalized,
                    prefix="validation",
                    epoch=epoch,
                    step=iteration,
                )
            except Exception as e:
                if logging_service:
                    logging_service.log_warning(f"Validation image save failed: {e}")
