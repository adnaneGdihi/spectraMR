"""A trained segmenter, frozen, scoring how much of the reference's labels a prediction keeps.

``validation.scoring.downstream_segmentation`` names the checkpoint; without it nothing is
loaded. The score is the Dice of ``segmenter(prediction)`` against ``segmenter(target)``, so it
needs no manual labels and measures agreement, not accuracy.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
from torch import nn

from spectramr.core.segmentation import (
    SCORE_KEY,
    mean_foreground_dice,
    normalise_segmentation_input,
)
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.checkpointing.restore import weights
from spectramr.infrastructure.services.downstream.segmentation_adapter import (
    BrainSegmentationAdapter,
)
from spectramr.infrastructure.validation.inference_settings import (
    resolve_inference_settings,
    scored_part,
)

logger = logging.getLogger(__name__)


class _Normalised(nn.Module):
    def __init__(self, model: nn.Module, mode: str) -> None:
        super().__init__()
        self.model, self.mode = model, mode

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.model(normalise_segmentation_input(image, self.mode))


def load_segmenter(
    checkpoint: Path | str, config_path: Path | str | None, device: torch.device
) -> tuple[nn.Module, int]:
    """``(segmenter with its input normalisation, class count)``; raises on a mismatch."""
    from spectramr.infrastructure.training.builders.model_builder import ModelBuilder
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
    from spectramr.models.init_registry import populate_model_registry

    if not Path(checkpoint).is_file():
        raise FileNotFoundError(f"downstream segmentation checkpoint not found: {checkpoint}")
    settings, _ = resolve_inference_settings(config_path, checkpoint)
    strategy = TrainingStrategyFactory().get_strategy_class(settings)
    training = settings.training
    block = training.segmentation if training is not None else None
    if strategy.__name__ != "SegmentationStrategy" or block is None:
        raise ConfigurationError(
            f"{checkpoint} was trained by {strategy.__name__}, not SegmentationStrategy."
        )
    if settings.model.in_channels != 1:
        raise ConfigurationError(
            f"downstream scoring feeds one magnitude channel; {checkpoint} takes "
            f"{settings.model.in_channels}."
        )
    populate_model_registry()
    model = ModelBuilder(settings, device).build_generator().validate().build()["generator"]
    weights(checkpoint, scored_part(settings), model, policy="exact")
    return _Normalised(model, block.input_normalization), int(settings.model.out_channels)


class DownstreamSegmentationScorer:
    """``(prediction, target) -> {SCORE_KEY: foreground Dice}`` on ``(B, C, H, W)`` images."""

    def __init__(self, segmenter: nn.Module, num_classes: int, device: torch.device) -> None:
        self.num_classes = num_classes
        self._adapter = BrainSegmentationAdapter(
            segmenter, task_name="segmentation", num_classes=num_classes, device=device
        )

    @classmethod
    def from_config(cls, spec: Any, device: torch.device) -> DownstreamSegmentationScorer:
        segmenter, classes = load_segmenter(spec.checkpoint, spec.config, device)
        logger.info(
            "[validation] downstream_segmentation: ON, %d classes from %s", classes, spec.checkpoint
        )
        return cls(segmenter, classes, device)

    def __call__(self, prediction: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
        if prediction.ndim != 4:
            raise ValueError(f"downstream segmentation scores 2-D batches, got {prediction.shape}")
        predicted = self._adapter.forward(prediction).argmax(1)
        reference = self._adapter.forward(target).argmax(1)
        dice = mean_foreground_dice(predicted, reference, self.num_classes)
        return {SCORE_KEY: float(dice)}
