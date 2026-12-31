"""``validation.scoring.downstream_segmentation``: attach the frozen scorer to the computer."""

from __future__ import annotations

from typing import Any

from spectramr.domain.exceptions import ConfigurationError

#: Classes whose ``validation_step`` scores through ``MetricViews.compute``, which runs the scorer.
_SCORING_OWNERS = frozenset(
    {"MetricsMixin", "ModelValidationMixin", "ReconstructionTrainingStrategy"}
)


def attach_downstream_scorer(strategy: Any, computer: Any, config: Any) -> None:
    """Load the declared segmenter once onto ``computer``; raise where it could not run."""
    validation = getattr(config, "validation", None)
    scoring = None if validation is None else validation.scoring
    if scoring is None:
        return
    spec = getattr(scoring, "downstream_segmentation", None)
    if spec is None:
        return
    owner = next(k for k in type(strategy).__mro__ if "validation_step" in k.__dict__)
    if owner.__name__ not in _SCORING_OWNERS:
        raise ConfigurationError(
            f"validation.scoring.downstream_segmentation is not scored by "
            f"{type(strategy).__name__}.validation_step ({owner.__name__}); remove it."
        )
    if not scoring.enable_image_metrics or not computer.get_metric_names():
        raise ConfigurationError(
            "validation.scoring.downstream_segmentation is scored with the image metrics: "
            "declare validation.scoring.compute and keep enable_image_metrics on."
        )
    from spectramr.infrastructure.services.downstream.segmentation_scorer import (
        DownstreamSegmentationScorer,
    )

    computer.downstream_scorer = DownstreamSegmentationScorer.from_config(spec, strategy.device)
