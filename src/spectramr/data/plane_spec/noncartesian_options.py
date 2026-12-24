"""The ``noncartesian_samples`` route's refusals and ``DatasetIndex`` options, from config alone.

The route hands every slice over as measured: its samples, geometry and coil maps have one scale and
one order, which a transform, a normalization or a coil compression of the samples alone would break.
"""

from __future__ import annotations

from typing import Any

from spectramr.data.chain.normalization_plan import NormalizationPlan
from spectramr.data.index.noncartesian_index import ROUTE
from spectramr.data.plane_spec.coil_plan import coil_mode_of
from spectramr.data.precision import PrecisionPlan, precision_options
from spectramr.data.staging.plane_sources import PLANE_SOURCES

__all__ = ["ROUTE", "noncartesian_defects", "noncartesian_split", "require_served"]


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


def noncartesian_defects(data: Any) -> list[tuple[str, str]]:
    """``(yaml key, message)`` for everything ``data`` declares that this route would not apply."""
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
            f"{ROUTE} serves the samples as they were acquired and does not apply {key}: unset it.",
        )
        for key, value in declared.items()
        if value
    ]
    if not source.index_path:
        key = "data.source.index_path"
        out.append((key, f"{ROUTE} reads a manifest: set {key}."))
    return out


def require_served(data: Any) -> None:
    """Raise with every defect of ``data``."""
    if defects := noncartesian_defects(data):
        raise ValueError(" | ".join(message for _, message in defects))


def noncartesian_split(
    data: Any, *, validation: bool, precision: PrecisionPlan
) -> tuple[str, list[tuple[str, Any]]]:
    """The spec's item, the same for every role: the files hold samples as given, no grid."""
    del validation
    require_served(data)
    source = PLANE_SOURCES[ROUTE]
    return source.kind, source.options([("kspace_roles", []), *precision_options(precision)])
