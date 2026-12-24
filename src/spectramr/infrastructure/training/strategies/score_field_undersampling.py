"""The declared undersampling record of ``ScoreFieldTomographyStrategy`` validation.

Split out of ``score_field_tomography_strategy``: resolves ``undersampling:`` and the
acquisition axis into the mask recipe the validation mask is drawn from.
"""

from __future__ import annotations

from typing import Any

from spectramr.infrastructure.physics.line_axis import line_axis_for
from spectramr.infrastructure.physics.sampling import ACCELERATOR_TO_MASK_TYPE, MaskType
from spectramr.infrastructure.physics.sampling_registry import SamplingPatternRegistry
from spectramr.infrastructure.training.strategies.rng_streams import run_plan

__all__ = ["score_field_mask_seed", "undersampling_record"]


def score_field_mask_seed(mask_seed: int | None) -> int:
    """The declared ``undersampling.mask_seed``, else the plan's ``mask`` stream (32 bits: NumPy masks)."""
    if mask_seed is not None:
        return int(mask_seed)
    return run_plan().stream_bits("mask", "score_field", bits=32)


def undersampling_record(strategy: Any) -> dict[str, Any]:
    """The declared undersampling the validation mask is drawn from (raises on unsupported)."""
    us = getattr(strategy.config, "undersampling", None)
    if us is None:
        raise ValueError(
            "ScoreFieldTomographyStrategy validation reconstructs from undersampled "
            "k-space and needs an `undersampling:` block (base_acceleration, "
            "center_fraction)."
        )
    direction = getattr(us, "mask_direction", None)
    if direction is None:
        raise ValueError(
            "ScoreFieldTomographyStrategy validation needs undersampling.mask_direction "
            "(phase/readout, or y/x) and data.acquisition.phase_encode_axis for phase/readout."
        )
    acq = getattr(strategy.config.data, "acquisition", None)
    line_axis = line_axis_for(direction, getattr(acq, "phase_encode_axis", None))
    raw = str(us.acceleration_type).strip().lower()
    try:
        mask_type = MaskType(raw)
    except ValueError:
        canonical = SamplingPatternRegistry.resolve(raw)  # raises on an unknown name
        mask_type = ACCELERATOR_TO_MASK_TYPE.get(canonical)
        if mask_type is None:
            raise ValueError(
                f"undersampling.acceleration_type={raw!r} is accelerator-only and has no "
                f"static mask; supported: {sorted(ACCELERATOR_TO_MASK_TYPE)}"
            ) from None
    seed = score_field_mask_seed(us.mask_seed)
    return {
        "mask_type": mask_type.value,
        "acceleration": float(us.base_acceleration),
        "center_fraction": float(us.center_fraction),
        "density_power": float(us.density_power),
        "seed": int(seed),
        "line_axis": line_axis,
    }
