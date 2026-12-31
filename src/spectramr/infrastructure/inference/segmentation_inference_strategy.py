"""Inference of a segmentation checkpoint: the written volume is the label map."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.config.schemas.enums import TrainingModeTypes
from spectramr.core.segmentation import normalise_segmentation_input
from spectramr.domain.exceptions import ConfigurationError

from .base_inference_strategy import BaseInferenceStrategy


class SegmentationInferenceStrategy(BaseInferenceStrategy):
    """Normalise as training did, forward once, take the arg-max class per pixel."""

    @property
    def training_mode(self) -> TrainingModeTypes:
        return TrainingModeTypes.SUPERVISED

    def preprocess_input(self, input_tensor: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        block = (self.config.get("training") or {}).get("segmentation")
        if block is None:
            raise ConfigurationError("segmentation inference needs training.segmentation.")
        return normalise_segmentation_input(
            input_tensor.to(self.device), block["input_normalization"]
        )

    def run_inference(self, input_tensor: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self.model(input_tensor).argmax(dim=1, keepdim=True).to(torch.float32)

    def postprocess_output(self, output_tensor: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return output_tensor.detach()
