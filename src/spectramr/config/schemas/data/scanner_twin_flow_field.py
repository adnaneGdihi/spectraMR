"""``data.scanner_twin.phase_contrast.flow_field``: blood whose velocity is read from a file, such as a
computed flow. The file is the user's; the patient around it is SIMULATED."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from spectramr.config.schemas.data.scanner_twin_options import changed

__all__ = ["FLOW_SUFFIXES", "ScannerTwinFlowFieldSchema", "check_flow_field"]

FLOW_SUFFIXES = (".npz", ".h5", ".hdf5")
_KEY = "scanner_twin.phase_contrast.flow_field"
Row = tuple[float, float, float]


class ScannerTwinFlowFieldSchema(BaseModel):
    """One velocity field over a beat, in every patient at the same place. The other blood rests."""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    file: str = Field(
        description="An .npz or HDF5 file with velocity_cm_s (T, 3, nz, ny, nx), its T even steps over a beat "
        "from the R wave on, spacing_mm and first_mm (x, y, z), and, if it has one, lumen (nz, ny, nx)."
    )
    shift_mm: Row = Field(
        (0.0, 0.0, 0.0), description="Where the origin of its grid is in the patient."
    )
    rotation: tuple[Row, Row, Row] | None = Field(
        None, description="Turns the axes of its grid into those of the patient; unset: they agree."
    )
    rr_ms: float = Field(900.0, ge=300, le=2000, description="The length of the beat.")

    @field_validator("file")
    @classmethod
    def readable(cls, value: str) -> str:
        if Path(value).suffix not in FLOW_SUFFIXES:
            raise ValueError(
                f"flow_field.file must end in one of {list(FLOW_SUFFIXES)}, got {value!r}"
            )
        return value

    @field_validator("rotation")
    @classmethod
    def turns(cls, value: tuple[Row, Row, Row] | None) -> tuple[Row, Row, Row] | None:
        if value is not None:
            turn = np.asarray(value)
            if not np.allclose(turn @ turn.T, np.eye(3), atol=1e-6) or np.linalg.det(turn) < 0:
                raise ValueError(
                    "flow_field.rotation must be a rotation: orthogonal, and no mirror"
                )
        return value


def check_flow_field(config: Any) -> None:
    """Refuse by name what the drawn blood of a scan reads and a flow from a file does not."""
    row = config.phase_contrast
    if row is None or row.flow_field is None:
        return
    names = (
        "profile", "speed_scale", "speeds", "jet", "vessel_physics", "cerebral_vessels", "csf", "views",
    )  # fmt: skip
    if found := changed(row, names):
        raise ValueError(
            f"{_KEY}: the file sets the blood, so phase_contrast does not read {', '.join(found)}"
        )
