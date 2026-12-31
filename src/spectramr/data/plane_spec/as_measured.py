"""What a route that serves its files as they were measured refuses of a data block."""

from __future__ import annotations

from typing import Any

from spectramr.data.chain.normalization_plan import NormalizationPlan
from spectramr.data.plane_spec.coil_plan import coil_mode_of

__all__ = ["as_measured_defects"]


def _normalization(data: Any) -> dict[str, bool]:
    """Which normalization knobs of ``data`` are in effect, by the plan the loader resolves."""
    try:
        plan = NormalizationPlan.from_config(data)
    except ValueError:  # an image normalizer that would run on complex k-space
        return {"data.processing.normalization_type": True}
    return {
        "data.processing.enable_kspace_normalization": plan.kspace.enabled,
        "data.processing.normalization_type": plan.domain == "image",
        "data.processing.enable_log_scaling": plan.kspace.log_scaling,
    }


def as_measured_defects(data: Any, route: str) -> list[tuple[str, str]]:
    """``(yaml key, message)`` for everything ``data`` declares that ``route``, which serves its
    files as they are, would not apply."""
    source = data.source
    declared = {
        "data.processing.transforms": data.processing.transforms,
        **_normalization(data),
        "data.augmentation.enabled": data.augmentation.enabled,
        "data.coils.processing_mode": coil_mode_of(data, "none") != "none",
        "data.source.validation_index_path": getattr(source, "validation_index_path", None),
        "data.source.test_index_path": getattr(source, "test_index_path", None),
    }
    out = [
        (
            key,
            f"{route} serves the samples as they were acquired and does not apply {key}: unset it.",
        )
        for key, value in declared.items()
        if value
    ]
    if not source.index_path:
        key = "data.source.index_path"
        out.append((key, f"{route} reads a manifest: set {key}."))
    return out
