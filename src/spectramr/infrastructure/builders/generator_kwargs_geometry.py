"""Hand a solver the volume geometry and the scan values that the data block states."""

from __future__ import annotations

from typing import Any

from spectramr.models.generators.classical_recon_scan import PARAMETER_FIELDS, scan_values
from spectramr.models.generators.classical_recon_volumes import geometry_parameters


def inject_field_geometry(
    config: Any, kwargs: dict[str, Any], contract: Any, owners: dict[str, str]
) -> None:
    """Set ``field_geometry`` on a constructor that names it, from the data block alone."""
    if "field_geometry" not in contract.accepted:
        return
    if "field_geometry" in kwargs:
        raise ValueError(
            "model.model_kwargs.field_geometry is framework-owned: state "
            "data.quantitative.voxel_size_mm and field_direction."
        )
    block = getattr(getattr(config, "data", None), "quantitative", None)
    if getattr(block, "voxel_size_mm", None) is None:
        return
    kwargs["field_geometry"] = geometry_parameters(block.voxel_size_mm, block.field_direction)
    owners["field_geometry"] = "data.quantitative"


def inject_scan_values(
    config: Any, kwargs: dict[str, Any], contract: Any, owners: dict[str, str]
) -> None:
    """Set ``scan_values`` on a constructor that names it, from ``data.acquisition_metadata``."""
    if "scan_values" not in contract.accepted:
        return
    if "scan_values" in kwargs:
        raise ValueError(
            "model.model_kwargs.scan_values is framework-owned: state "
            "data.acquisition_metadata.defaults."
        )
    stated = scan_values(getattr(config, "data", None))
    if values := {field: v for field, v in stated.items() if field in PARAMETER_FIELDS}:
        kwargs["scan_values"] = values
        owners["scan_values"] = "data.acquisition_metadata"
