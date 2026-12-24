"""The AMP helper ``BaseTrainingStrategy.__init__`` builds, with AMP off, for bare-instance stubs."""

from __future__ import annotations

import torch

from spectramr.infrastructure.training.mixed_precision import (
    MixedPrecisionConfig,
    MixedPrecisionIntegrationHelper,
)


def amp_off_helper() -> MixedPrecisionIntegrationHelper:
    return MixedPrecisionIntegrationHelper(
        MixedPrecisionConfig(enabled=False, enable_complex_support=False), torch.device("cpu")
    )
