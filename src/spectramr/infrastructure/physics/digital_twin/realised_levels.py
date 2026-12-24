"""The degradation levels a twin realises, as plain JSON values."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from spectramr.config.schemas.severity_axes import NATIVE_DEGRADATION_AXES
from spectramr.infrastructure.physics.digital_twin.levels import (
    _NATIVE_NOMINAL_KNOB,
    _NATIVE_STAGE_FLAGS,
    TRAINING_CORRUPTION_FACTOR,
)
from spectramr.infrastructure.physics.digital_twin.undersampling import (
    center_line_count,
    kept_line_count,
    max_realisable_acceleration,
    realised_acceleration,
)
from spectramr.infrastructure.physics.snr import SNR_CONVENTION


def undersampling_line_count(self) -> int:
    """Lines along the axis the undersampling mask drops, from ``im_size``."""
    return int(self.im_size[0] if self.undersampling_line_dim == -2 else self.im_size[1])


def _operating_acceleration(self, acceleration: float, cf: float) -> float:
    """The rate the mask is drawn at: ``acceleration`` ramped by the undersampling cf."""
    return 1.0 + (acceleration - 1.0) * self._get_effective_cf("undersampling", cf)


def _mask_levels(self, acceleration: float, cf: float) -> dict[str, Any]:
    """Requested, drawn and realised rate of the mask at ``acceleration`` and ``cf``."""
    n_lines = self.undersampling_line_count
    drawn = self._operating_acceleration(acceleration, cf) if acceleration > 1.0 else 1.0
    if drawn <= 1.0:
        return {"nominal": acceleration, "drawn": 1.0, "realised": 1.0, "kept_lines": n_lines}
    realised = realised_acceleration(drawn, n_lines, self.center_fraction)
    return {
        "nominal": acceleration,
        "drawn": drawn,
        "realised": realised if math.isfinite(realised) else None,
        "kept_lines": kept_line_count(drawn, n_lines, self.center_fraction),
    }


def _axis_levels(self, axis: str, cf: float) -> dict[str, Any]:
    """Enabled flag, nominal knob and effective cf of one axis at ``cf``."""
    knob = _NATIVE_NOMINAL_KNOB.get(axis)
    if axis in NATIVE_DEGRADATION_AXES:
        flag = _NATIVE_STAGE_FLAGS.get(axis)
        enabled = True if flag is None else bool(getattr(self, flag))
    else:
        enabled = axis in self._registry_degradations
    nominal = None if knob is None else getattr(self, knob)
    return {
        "enabled": enabled,
        "knob": None if knob is None else knob.lstrip("_"),
        "nominal": list(nominal) if isinstance(nominal, tuple) else nominal,
        "effective_cf": self._get_effective_cf(axis, cf) if enabled else None,
    }


def realised_levels(
    self,
    *,
    ood_accelerations: Sequence[float] | None = None,
) -> dict[str, Any]:
    """The degradation levels this twin realises at training, as plain JSON values.

    Evaluated at ``corruption_factor = TRAINING_CORRUPTION_FACTOR``, the forward default
    every twin strategy trains at. ``ood_accelerations`` (the declared rungs) adds each
    rung's realised rate; left ``None`` it keeps its key out of the record. The held-out
    plan is recorded by ``held_out_plan.held_out_eval_provenance``.
    """
    cf = TRAINING_CORRUPTION_FACTOR
    axes = sorted(NATIVE_DEGRADATION_AXES) + list(self._registry_degradations)
    n_lines = self.undersampling_line_count
    training = self._mask_levels(self.acceleration if self.enable_undersampling else 1.0, cf)
    record: dict[str, Any] = {
        "operating_point": {"corruption_factor": cf},
        "im_size": list(self.im_size),
        "marker_type": self.marker_type,
        "motion_type": self.motion_type,
        "motion_composite": list(self.motion_composite),
        "undersampling": {
            "enabled": self.enable_undersampling,
            "nominal_acceleration": self.acceleration,
            **{k: v for k, v in training.items() if k != "nominal"},
            "n_lines": n_lines,
            "center_fraction": self.center_fraction,
            "center_lines": center_line_count(n_lines, self.center_fraction),
            "max_realisable_acceleration": max_realisable_acceleration(
                n_lines, self.center_fraction
            ),
            "mask_axis": self.undersampling_line_axis,
            "mask_dim": self.undersampling_line_dim,
        },
        "axes": {axis: self._axis_levels(axis, cf) for axis in axes},
        "progressive_degradations": list(self.progressive_degradations),
        "degradation_ranges": {k: list(v) for k, v in self.degradation_ranges.items()},
        "degradation_schedule": self.degradation_schedule,
        "degradation_schedules": dict(self.degradation_schedules),
        "severity_axes": self.severity_axes_provenance(),
        "scanner_profile": None if self.scanner_profile is None else self.scanner_profile.to_meta(),
        "snr_convention": SNR_CONVENTION,
        "noise_covariance": self.noise_covariance,
        "voxel_spacing": {
            "source": self.voxel_spacing_source,
            "fov_source": self.fov_source,
            "voxel_spacing_mm": list(self.voxel_spacing_mm),
            "native_matrix": None if self.native_matrix is None else list(self.native_matrix),
            "max_translation_mm": self.max_translation_mm,
            "motion_amplitude_mm": self.motion_amplitude_mm,
        },
    }
    if ood_accelerations is not None:
        record["ood_accelerations"] = [
            self._mask_levels(float(rate), cf) for rate in ood_accelerations
        ]
    return record
