"""The twin's default levels, native-stage tables and slice folding helpers."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch

from spectramr.config.schemas.physics import DigitalTwinConfig
from spectramr.config.schemas.severity_axes import NATIVE_DEGRADATION_AXES

if TYPE_CHECKING:
    from spectramr.infrastructure.physics.scanner_profile import ScannerProfile


def known_degradation_axes() -> frozenset[str]:
    """Every name ``progressive_degradations`` / ``degradation_ranges`` may use.

    The union of :data:`NATIVE_DEGRADATION_AXES` and the physics
    ``DEGRADATION_REGISTRY``, so every registered degradation is reachable from
    a config, not only from sim2rank's sweep.

    The import is deferred on purpose: the registry's 2-D kernels
    (``degradations/slice2d``) import *this* module, so a module-level import here
    would be circular.
    """
    from spectramr.infrastructure.physics.degradations import DEGRADATION_REGISTRY

    return NATIVE_DEGRADATION_AXES | frozenset(DEGRADATION_REGISTRY)


# ──────────────────────────────────────────────────────────────────────
# Full Digital Twin Simulator
# ──────────────────────────────────────────────────────────────────────


_MASK_AXIS_REQUIRED = (
    "DigitalTwinSimulator undersamples but mask_axis is unset. Declare "
    "physics.digital_twin.mask_axis: 'phase' or 'readout' (resolved through "
    "data.acquisition.phase_encode_axis); the former unset default masked rows "
    "(dim -2), which is the readout on M4Raw T1/T2/FLAIR data."
)


#: Native stage -> the flag that enables it. The receiver noise is absent: it always runs, and
#: it is the one native stage with a volume_3d form (white noise in 3-D k-space).
# Stages that build a term at im_size; the others accept any in-plane size, so only these
# need the entry check (probed on dev: each of these fails at 24x24 on a 16x16 twin).
_SIZE_BOUND_STAGES = ("b0", "b1", "chemical_shift", "magic_angle")


_NATIVE_STAGE_FLAGS: dict[str, str] = {
    "motion": "enable_motion",
    "b0": "enable_b0",
    "b1": "enable_b1",
    "undersampling": "enable_undersampling",
    "gibbs": "enable_gibbs",
    "chemical_shift": "enable_chemical_shift",
    "eddy_current": "enable_eddy_current",
    "spike_noise": "enable_spike_noise",
    "rf_zipper": "enable_rf_zipper",
    "rf_crosstalk": "enable_rf_crosstalk",
    "b0_distortion": "enable_b0_distortion",
    "gradient_nonlinearity": "enable_gradient_nonlinearity",
    "magic_angle": "enable_magic_angle",
}


#: Native axis -> the attribute its effective cf scales (motion's floor is private).
_NATIVE_NOMINAL_KNOB: dict[str, str] = {
    "motion": "_motion_severity",
    "noise": "snr_range",
    "b0": "b0_strength",
    "b1": "b1_strength",
    "undersampling": "acceleration",
    "gibbs": "gibbs_truncation",
    "chemical_shift": "chemical_shift_hz",
    "eddy_current": "eddy_strength",
    "spike_noise": "spike_probability",
    "rf_zipper": "rf_zipper_intensity",
    "rf_crosstalk": "crosstalk_fraction",
    "b0_distortion": "b0_strength",
    "gradient_nonlinearity": "gradient_nonlinearity_severity",
    "magic_angle": "magic_angle_t2_magic",
}


#: ``forward``'s default ``corruption_factor``; no twin strategy passes another at training.
TRAINING_CORRUPTION_FACTOR = 1.0


def _level(name: str) -> Any:
    """``DigitalTwinConfig``'s default for ``name``: the twin's one table of level defaults."""
    return DigitalTwinConfig.model_fields[name].get_default(call_default_factory=True)


_KSPACE_3D = (-3, -2, -1)


# The twin takes the canonical multislice (B, C, D, H, W) volume (geometry.SLICE_DIM == -3).
def _fold_slices(t: torch.Tensor | None) -> torch.Tensor | None:
    """``(B, C, D, H, W)`` -> ``(B*D, C, H, W)``: each slice of a stack is its own 2-D sample."""
    if t is None or t.dim() != 5:
        return t
    b, c, d, h, w = t.shape
    return t.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w)


def _unfold_slices(t: torch.Tensor, b: int, d: int) -> torch.Tensor:
    """The exact inverse of :func:`_fold_slices`; a batch-1 broadcast tensor gains a unit D."""
    if t.shape[0] == b * d:
        return t.reshape(b, d, *t.shape[1:]).permute(0, 2, 1, 3, 4)
    if t.shape[0] == 1:
        return t.unsqueeze(2)
    raise ValueError(f"cannot unfold batch {t.shape[0]} into {b} subjects x {d} slices")


def _reject_profile_conflicts(
    profile: ScannerProfile,
    im_size: tuple[int, int],
    b0_dwell_time: float,
    chemical_shift_hz: float,
) -> None:
    """With a profile, a native dwell or fat shift away from its default must equal the profile's.

    Compared by value against the schema default: the profile owns both quantities, so a
    differing explicit value is a second owner.
    """
    from spectramr.config.schemas.physics import DigitalTwinConfig

    defaults = DigitalTwinConfig.model_fields
    owned = {
        "b0_dwell_time": (b0_dwell_time, profile.readout_dwell_s(im_size[-1])),
        "chemical_shift_hz": (
            chemical_shift_hz,
            profile.chemical_shift_max_px() * profile.readout_bw_hz_per_px,
        ),
    }
    for key, (given, derived) in owned.items():
        default = defaults[key].default
        if not math.isclose(given, default) and not math.isclose(given, derived):
            raise ValueError(
                f"physics.digital_twin.{key}={given} conflicts with the "
                f"physics.digital_twin.acquisition profile {profile.name!r}, which derives "
                f"{key}={derived:.6g} from B0 and readout_bw_hz_per_px. The profile owns it: "
                f"drop {key} or the acquisition block."
            )
