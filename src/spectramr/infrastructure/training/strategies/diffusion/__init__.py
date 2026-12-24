"""Diffusion training strategies: the package behind ``strategies.diffusion.<Class>`` dotted paths."""

from spectramr.infrastructure.training.strategies.diffusion.config_reads import (
    noise_sigma_source,
    refuse_output_range_clamp,
    resolved_once,
)
from spectramr.infrastructure.training.strategies.diffusion.metric_merge import (
    as_validation_prediction,
    describe_nonfinite_prediction,
    drop_unmeasured_band_metrics,
    member_to_metric_kspace,
    merge_metric_passes,
    unmeasured_change_ratio,
)
from spectramr.infrastructure.training.strategies.diffusion.strategy import (
    DiffusionTrainingStrategy,
)
from spectramr.infrastructure.training.strategies.diffusion.validation_keys import (
    cold_model_input_key,
    rendered_validation_input,
    validation_loss_key,
)
from spectramr.infrastructure.training.strategies.diffusion.x_diffusion import (
    XDiffusionTrainingStrategy,
)

__all__ = [
    "DiffusionTrainingStrategy",
    "XDiffusionTrainingStrategy",
    "as_validation_prediction",
    "cold_model_input_key",
    "describe_nonfinite_prediction",
    "drop_unmeasured_band_metrics",
    "member_to_metric_kspace",
    "merge_metric_passes",
    "noise_sigma_source",
    "refuse_output_range_clamp",
    "rendered_validation_input",
    "resolved_once",
    "unmeasured_change_ratio",
    "validation_loss_key",
]
