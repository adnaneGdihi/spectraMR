"""A susceptibility record (``map_paths.chi``): its geometry against the config, and its region.

The field map and the reference are NaN outside the region the field was measured in. The
loader turns that into a ``mask`` and a zero-filled field, so no solver reads a NaN.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.config.schemas.data import QuantitativeConfigSchema

__all__ = ["check_susceptibility_geometry", "check_whole_volume_patch", "field_and_region"]

_GEOMETRY = ("voxel_size_mm", "field_direction")


def check_susceptibility_geometry(
    config: QuantitativeConfigSchema, index: list[dict[str, Any]]
) -> None:
    """Raise when a record's voxel size or field direction is not the one the config states."""
    if "chi" not in config.target_maps:
        return
    for i, record in enumerate(index):
        for key in _GEOMETRY:
            want, got = getattr(config, key), record.get(key)
            if got is None or len(got) != 3:
                raise ValueError(
                    f"Quantitative record {record.get('subject_id', i)!r}: a chi record states "
                    f"{key} as three numbers (row, column, slice); got {got}."
                )
            if any(abs(a - b) > 1e-3 for a, b in zip(want, got, strict=True)):
                raise ValueError(
                    f"Quantitative record {record.get('subject_id', i)!r} has {key} {got} and "
                    f"data.quantitative.{key} states {list(want)}, both (row, column, slice)."
                )


def check_whole_volume_patch(
    config: QuantitativeConfigSchema, index: list[dict[str, Any]], patch_size: Any
) -> None:
    """Raise when the loader would cut or pad a chi volume: each patch would be solved alone."""
    if "chi" not in config.target_maps:
        return
    for i, record in enumerate(index):
        shape = record.get("shape")
        if shape is None or list(patch_size) != list(shape):
            raise ValueError(
                f"Quantitative record {record.get('subject_id', i)!r} has shape {shape} and "
                f"data.sampling.patch_size is {patch_size}: a chi volume is served whole, so both "
                "must be the same three numbers."
            )


def field_and_region(
    field: torch.Tensor, reference: torch.Tensor, subject: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """The field map with 0 outside its finite region, and that region as float 0/1.

    Raises:
        ValueError: when the field has no finite voxel, or the reference none inside the region.
    """
    region = torch.isfinite(field)
    if not bool(region.any()):
        raise ValueError(f"Quantitative record {subject!r}: the field map has no finite voxel.")
    if not bool((torch.isfinite(reference) & region).any()):
        raise ValueError(
            f"Quantitative record {subject!r}: the chi reference has no finite voxel inside the "
            "field map's region."
        )
    return field.where(region, 0.0), region.to(field.dtype)
