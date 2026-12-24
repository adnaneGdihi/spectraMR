"""On the k-space filling cohort, validation coil maps read rung-measurable bins only.

Training and validation calibrate conditioning maps from the measured input before the
rung mask (``calibration_core.estimate_conditioning_smaps``). Under ``full_input_acs`` the
estimator reads the input's centred ACS box, which a high rung does not measure, so a
validation or test score is conditioned on k-space that rung never acquired. Under
``guaranteed_core`` it reads only the bins every rung keeps. On cohort arms validation
therefore refuses any other region, and checks, once per scored rung, that the core the
maps read lies inside that rung's mask. The audit refuses the same arms earlier
(witness ``cohort_maps_read_rung_measurable_bins``); both read :func:`cohort_region_defect`.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics.calibration_core import calibration_region
from spectramr.infrastructure.validation.cohort_scope import is_kspace_filling_cohort

__all__ = [
    "COHORT_REGION",
    "cohort_region_defect",
    "require_rung_measurable_maps",
    "unmeasured_core_bins",
]

#: The one region whose maps a cohort rung can always have measured.
COHORT_REGION = "guaranteed_core"


def cohort_region_defect(config: Any) -> str | None:
    """Why this cohort arm's validation maps read bins a rung did not measure; None if they cannot."""
    if not is_kspace_filling_cohort(config):
        return None
    region = calibration_region(config)
    if region == COHORT_REGION:
        return None
    return (
        f"physics.coil_processing.estimation.calibration_region={region} on a k-space "
        "filling cohort arm: validation and test coil maps are calibrated from the input before the "
        "rung mask, so they read ACS bins a high rung did not measure. Declare "
        f"calibration_region: {COHORT_REGION}."
    )


def unmeasured_core_bins(core: torch.Tensor, rung_mask: torch.Tensor) -> torch.Tensor:
    """Device count of core bins the rung's mask drops, in any row; the two broadcast.

    Raises:
        RuntimeError: the mask does not broadcast onto the core's plane.
    """
    kept = (rung_mask.real if torch.is_complex(rung_mask) else rung_mask) > 0
    try:
        return ((core > 0) & ~kept).sum()
    except RuntimeError as exc:
        raise RuntimeError(
            f"rung mask {tuple(rung_mask.shape)} does not broadcast onto the coil-map core "
            f"{tuple(core.shape)}, so the bins the maps read cannot be checked against it."
        ) from exc


def require_rung_measurable_maps(
    config: Any, process: Any, measurement: torch.Tensor, rung_mask: torch.Tensor | None
) -> None:
    """Raise unless this validation rung's coil maps read only bins the rung measured.

    Validation only: the core check costs one host sync per scored rung.

    Raises:
        ConfigurationError: a cohort arm on a region other than ``guaranteed_core``.
        RuntimeError: a core bin the rung's mask drops.
    """
    defect = cohort_region_defect(config)
    if defect is not None:
        raise ConfigurationError(defect)
    if rung_mask is None or not is_kspace_filling_cohort(config):
        return
    shape = (int(measurement.shape[-2]), int(measurement.shape[-1]))
    core = process.guaranteed_core_plane(shape, measurement.device)
    missing = int(unmeasured_core_bins(core.to(rung_mask.device), rung_mask))
    if missing:
        raise RuntimeError(
            f"{missing} guaranteed-core bin(s) are not kept by this validation rung's mask: the "
            "coil maps would read k-space the rung did not measure."
        )
