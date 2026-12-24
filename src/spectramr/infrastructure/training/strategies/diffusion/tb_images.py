"""TensorBoardImageLogger: logs validation images for DiffusionTrainingStrategy."""

from collections.abc import Mapping
from typing import Any

import torch

from spectramr.infrastructure.training.strategies.diffusion.tb_panels import log_panels, save_images
from spectramr.infrastructure.training.strategies.diffusion.tb_render import render_images


class TensorBoardImageLogger:
    def __init__(self, host) -> None:
        self.host = host

    def log(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        inputs: torch.Tensor | None,
        metrics: dict,
        batch_idx: int = 0,
        is_image_domain: bool = False,
        inputs_are_image: bool = False,
        cascade_level: float | None = None,
        federated_target_channel_start: "torch.Tensor | int | None" = None,
        context: "Mapping[str, Any] | None" = None,
    ) -> None:
        return _log(
            self.host,
            predictions,
            targets,
            inputs,
            metrics,
            batch_idx,
            is_image_domain,
            inputs_are_image,
            cascade_level,
            federated_target_channel_start,
            context,
        )


def _first_sample(t: torch.Tensor) -> torch.Tensor:
    """Sample 0 with its batch axis; a bare ``[H, W]`` plane has none and passes through."""
    return t if t.dim() < 3 else t[:1]


def _log(
    self,
    predictions: torch.Tensor,
    targets: torch.Tensor,
    inputs: torch.Tensor | None,
    metrics: dict,
    batch_idx: int = 0,
    is_image_domain: bool = False,
    inputs_are_image: bool = False,
    cascade_level: float | None = None,
    federated_target_channel_start: "torch.Tensor | int | None" = None,
    context: "Mapping[str, Any] | None" = None,
) -> None:
    # DEBUG: Log entry to this method
    if not hasattr(self, "logging_service") or self.logging_service is None:
        return

    try:
        # DEBUG: Log method entry
        self.logging_service.log_info(
            "[DiffusionValidation] _log_validation_images_to_tensorboard ENTRY"
        )

        step = self._validation_image_step()

        # ✅ SSOT: Direct access to logging config (trust schema defaults)
        logging_config = self.config.logging

        # DEBUG: Log config values
        if logging_config:
            self.logging_service.log_info(
                f"[DiffusionValidation] log_validation_images = {logging_config.images.log_validation}"
            )

        if logging_config and not logging_config.images.log_validation:
            self.logging_service.log_info(
                "[DiffusionValidation] EARLY RETURN: log_validation_images is False"
            )
            return

        # ✅ SSOT: Extract max_images_per_batch from config schema (default: 4)
        max_images = logging_config.images.max_per_batch or 4

        # Three consumers read what is built below: the TensorBoard panels
        # and the on-disk PNGs (first batch only -- later batches overwrite
        # the same tags at the same step), and the report-case recorder /
        # per-case sink (every batch). Past batch 0 with no recorder or sink
        # the method returns before building anything; batch 0 always
        # builds the magnitudes, and only the panels need a writer.
        recorder = getattr(self, "_report_case_recorder", None)
        sink = getattr(self, "_per_case_metric_sink", None)
        _feeds_recorder = (recorder is not None and getattr(recorder, "enabled", False)) or (
            sink is not None and getattr(sink, "enabled", False)
        )
        _first_batch = batch_idx == 0
        _has_writer = bool(
            getattr(self.logging_service, "_enable_tensorboard", False)
            and getattr(self.logging_service, "_writer", None)
        )
        _panels = _first_batch and _has_writer
        if not (_first_batch or _feeds_recorder):
            self.validation_step_count = getattr(self, "validation_step_count", 0) + 1
            return
        if not _first_batch:
            # Past batch 0 only the recorder reads the renders, and it keeps sample 0.
            predictions, targets = _first_sample(predictions), _first_sample(targets)
            inputs = None if inputs is None else _first_sample(inputs)

        (
            _ensure_4d,
            _reduce_to_single_channel,
            images_dict,
            kspace_to_image,
            pred_mag,
            target_mag,
            to_magnitude,
        ) = render_images(
            self, federated_target_channel_start, is_image_domain, max_images, predictions, targets
        )

        log_panels(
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
        )

        save_images(
            self, batch_idx, cascade_level, is_image_domain, max_images, pred_mag, step, target_mag
        )

    except Exception as e:
        self.logging_service.log_error(f"Failed to log validation images: {e!s}")
        raise
