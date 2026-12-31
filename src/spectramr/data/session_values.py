"""What a session file may state of a contrast, and which stored values are no measurement."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from spectramr.config.schemas.data.scanner_twin_lines import COLUMNS, ROWS

__all__ = ["ACQUISITION_NAMES", "ACQUISITION_VALUES", "checked_slice", "stated_values"]

#: Numbers a contrast may state. ``voxel_mm`` is (y, x, slice); ``noise_sd``, one number or one a
#: slice, is of one component of a sample; ``header_flip_deg`` is never read as ``FA_deg``.
#: ``phase_encode_axis`` is -2 where a measured line is a row of the k-space, -1 where it is a column.
ACQUISITION_VALUES = (
    "TR_ms", "TE_ms", "TI_ms", "FA_deg", "b_s_per_mm2", "averages", "echo_train", "field_t",
    "voxel_mm", "noise_sd", "minutes", "contrast_dose_mmol_kg", "header_flip_deg",
    "phase_encode_axis",
)  # fmt: skip
#: Texts a contrast may state: its signal formula, the arm's protocol it is, its labelling state.
ACQUISITION_NAMES = ("family", "protocol", "asl")
#: Values no scan has at or below zero, and those it has not below.
_POSITIVE = ("TR_ms", "TE_ms", "field_t", "voxel_mm", "FA_deg", "echo_train", "averages")
_NOT_NEGATIVE = ("TI_ms", "b_s_per_mm2", "noise_sd", "contrast_dose_mmol_kg")


def stated_values(where: str, found: Mapping[str, Any], slices: int) -> dict[str, Any]:
    """The attributes ``found`` of a contrast as texts, numbers and tuples; one that cannot be raises."""
    out: dict[str, Any] = {k: str(found[k]) for k in ACQUISITION_NAMES if k in found}
    for key in (k for k in ACQUISITION_VALUES if k in found):
        value = np.asarray(found[key], dtype=np.float64)
        shapes = {"voxel_mm": ((3,),), "noise_sd": ((), (slices,))}.get(key, ((),))
        if (
            value.shape not in shapes
            or not np.isfinite(value).all()
            or (key in _POSITIVE and value.min() <= 0)
            or (key in _NOT_NEGATIVE and value.min() < 0)
            or (key == "phase_encode_axis" and value not in (ROWS, COLUMNS))
        ):
            raise ValueError(f"{where}: {key} is {found[key]!r}")
        out[key] = tuple(value.tolist()) if value.ndim else float(value)
    return out


def checked_slice(where: str, name: str, value: torch.Tensor) -> torch.Tensor:
    """``value``, a slice of the dataset ``name``; what would pass for a measurement and is none raises."""
    if name in ("kspace", "coil_maps") and not value.is_complex():
        raise ValueError(f"{where} is {value.dtype}, not complex")
    if name == "mask" and not bool(((value == 0) | (value == 1)).all()):
        raise ValueError(f"{where} has values other than 0 and 1")
    if not bool(value.isfinite().all()):
        raise ValueError(f"{where} has values that are not finite")
    return value
