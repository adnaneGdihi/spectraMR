"""The dataset-option builders that read only ``settings.data``, one per family."""

from __future__ import annotations

from typing import Any

from spectramr.data.plane_spec.dataset_options import (
    cine_options,
    preprocessed_options,
    quantitative_options,
)
from spectramr.data.precision import plan_for


def cine_options_of(
    settings: Any, *, validation: bool, patch: dict[str, Any] | None
) -> dict[str, Any]:
    """Cine: ``data.temporal`` as both splits' ``CineMRIDataset`` reads it."""
    return dict(cine_options(settings.data.temporal, precision=plan_for(settings.data)))


def quantitative_options_of(
    settings: Any, *, validation: bool, patch: dict[str, Any] | None
) -> dict[str, Any]:
    """Quantitative: ``data.quantitative`` as both splits' ``QuantitativeMapDataset`` reads it."""
    quantitative = settings.data.quantitative
    return dict(quantitative_options(quantitative, precision=plan_for(settings.data)))


def preprocessed_options_of(
    settings: Any, *, validation: bool, patch: dict[str, Any] | None
) -> dict[str, Any]:
    """Preprocessed: the k-space roles of both splits' ``PreprocessedMRIDataset``, from the task
    and artifacts the instantiator passes (``task_type`` is no schema field: reconstruction)."""
    data = settings.data
    return dict(
        preprocessed_options(
            task_type=getattr(data, "task_type", "reconstruction"),
            input_artifact=data.domain.input_artifact,
            target_artifact=data.domain.target_artifact,
            precision=plan_for(data),
        )
    )
