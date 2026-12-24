"""The digital twin as a plane plan: the stages it runs, each at its own effective severity, and
its levels (``degrade/twin_plan.rs`` is what runs it).

Owner: ``DigitalTwinSimulator`` (``infrastructure/physics/digital_twin/``). The plan is read off a
built twin, never re-derived: ``_get_effective_cf`` resolves progressive degradations, ranges,
schedules and ``severity_axes``; the scanner profile gives the field scale, dwell, fat shift and B1
field; ``voxel_spacing_mm`` the motion's pixel size. What the plane does not serve raises by name.
"""

from __future__ import annotations

from typing import Any

from spectramr.infrastructure.physics.degradations.geometry import AcquisitionMode
from spectramr.infrastructure.physics.digital_twin.levels import (
    _NATIVE_STAGE_FLAGS,
    TRAINING_CORRUPTION_FACTOR,
)
from spectramr.infrastructure.physics.digital_twin.voxel_spacing import mean_in_plane_mm

__all__ = ["STAGE_ORDER", "twin_plan"]

#: The stages in the order ``DigitalTwinSimulator._native_stages`` applies them; the receiver
#: noise has no flag, it always runs.
STAGE_ORDER = (
    "motion", "b0_distortion", "gradient_nonlinearity", "magic_angle", "b1", "b0", "gibbs",
    "chemical_shift", "eddy_current", "spike_noise", "rf_zipper", "noise", "undersampling",
    "rf_crosstalk",
)  # fmt: skip

#: Twin attributes of the same name as the level they set.
_LEVELS = (
    "max_translation_mm", "max_rotation", "b0_strength", "acceleration", "gibbs_truncation",
    "chemical_shift_hz", "eddy_strength", "spike_probability", "b0_dwell_time",
    "gradient_nonlinearity_severity", "magic_angle_te", "magic_angle_t2_base",
    "magic_angle_t2_magic", "magic_angle_collagen_fraction", "center_fraction", "b1_strength",
    "crosstalk_fraction", "rf_zipper_location", "rf_zipper_intensity",
)  # fmt: skip


def _refuse(what: str, why: str) -> ValueError:
    return ValueError(f"DigitalTwinDegradation on the plane: {what} is not served ({why}).")


def _check_served(twin: Any, *, degradation_only: bool, registry_tail: bool) -> None:
    """Raise, by name, for each twin option the plane does not run."""
    if not degradation_only:
        raise _refuse("degradation_only=False", "marker embedding and the coil-map RSS path")
    if twin.motion_composite:
        raise _refuse(f"motion_composite={twin.motion_composite}", "one rigid_motion is ruled")
    if twin.enable_motion and twin.motion_type != "rigid":
        raise _refuse(f"motion_type={twin.motion_type!r}", "one rigid_motion is ruled")
    if twin._registry_degradations and not registry_tail:
        raise _refuse(
            f"progressive_degradations naming registry axes {list(twin._registry_degradations)}",
            "the twin applies them after its native stages",
        )
    if twin.noise_covariance != "white":
        raise _refuse(f"noise_covariance={twin.noise_covariance!r}", "white receiver noise only")
    geometry = twin.acquisition_geometry
    if geometry is not None and geometry.mode is AcquisitionMode.MULTISLICE_2D:
        raise _refuse("a multislice_2d scanner profile", "slices are corrupted one by one")
    if twin.enable_undersampling and twin.undersampling_line_dim != -2:
        raise _refuse(
            f"mask_axis resolving to dim {twin.undersampling_line_dim}",
            "the mask drops lines of the canonical readout axis; the plane masks the phase axis",
        )
    if twin.enable_magic_angle and twin.marker_type != "none":
        raise _refuse(
            f"magic_angle with marker_type={twin.marker_type!r}",
            "its collagen patches avoid the marker corners, which the plane does not build",
        )


def twin_plan(
    twin: Any,
    *,
    degradation_only: bool = True,
    cf: float = TRAINING_CORRUPTION_FACTOR,
    registry_tail: bool = False,
) -> tuple[list[tuple[str, float]], dict[str, Any]]:
    """``(stages, levels)`` of ``twin`` at corruption factor ``cf``: the arguments of the native
    ``degrade_twin_into``. ``twin`` is a ``DigitalTwinSimulator`` (a provider's ``ran`` twin).

    ``registry_tail=True`` says the caller applies the twin's registry axes to the plan's output.
    """
    _check_served(twin, degradation_only=degradation_only, registry_tail=registry_tail)
    stages = [
        (stage, float(twin._get_effective_cf(stage, cf)))
        for stage in STAGE_ORDER
        if stage == "noise" or getattr(twin, _NATIVE_STAGE_FLAGS[stage])
    ]
    levels: dict[str, Any] = {name: float(getattr(twin, name)) for name in _LEVELS}
    spacing = twin.voxel_spacing_mm
    levels.update(
        motion_severity=float(twin._motion_severity),
        magic_angle_tissue_class=str(twin.magic_angle_tissue_class),
        snr_min=float(twin.snr_range[0]),
        snr_max=float(twin.snr_range[1]),
        motion_voxel_mm=mean_in_plane_mm(spacing),
    )
    if twin.scanner_profile is not None:
        levels.update(
            b0_field_scale=float(twin._b0_field_scale()),
            b1_field_t=float(twin.scanner_profile.b0_T),
            readout_bw_hz_per_px=float(twin.scanner_profile.readout_bw_hz_per_px),
            chemical_shift_px=float(twin.chemical_shift_pixels),
            fat_fraction=float(twin.scanner_profile.fat_fraction),
            b0_shift_sequence=str(twin._b0_sequence),
        )
    return stages, levels
