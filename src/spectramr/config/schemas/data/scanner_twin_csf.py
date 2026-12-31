"""``data.scanner_twin.phase_contrast.csf``: cerebrospinal fluid that a velocity-encoded scan of a brain
shows. SIMULATED; ``spectramr_io.csf_flow`` names the papers its stroke volumes and phases come from.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from spectramr.config.schemas.data.scanner_twin_options import changed
from spectramr.config.schemas.data.scanner_twin_vessel_nets import cell_mm
from spectramr.core.native_extension import extension_submodule

__all__ = [
    "ScannerTwinCsfBreathSchema",
    "ScannerTwinCsfSchema",
    "check_csf",
    "csf_heights",
    "leaves_reference",
]

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)
_KEY = "scanner_twin.phase_contrast.csf"
Range = tuple[float, float]


class ScannerTwinCsfBreathSchema(BaseModel):
    """The speed that breathing adds, one number for all heart phases."""

    model_config = _FROZEN

    phase: Range = Field(
        (0.0, 1.0),
        description="Range of the share of the breath at which a patient is scanned; 0: inspiration begins.",
    )
    ventricles: float | None = Field(
        None,
        ge=0,
        description="Its peak in the ventricles over that of the beat; unset: published.",
    )
    neck: float | None = Field(
        None, ge=0, description="The same around the brain; unset: published."
    )

    @field_validator("phase")
    @classmethod
    def in_a_breath(cls, value: Range) -> Range:
        if not 0 <= value[0] <= value[1] <= 1:
            raise ValueError(f"{_KEY}.breath.phase needs 0 <= low <= high <= 1, got {value}")
        return value


class ScannerTwinCsfSchema(BaseModel):
    """CSF that moves back and forth with the heartbeat. In one slice it joins the blood; in a slab, whose scan
    takes one flow, the blood rests. Ranges are drawn per patient."""

    model_config = _FROZEN

    aqueduct_ul: Range | None = Field(
        None, description="Stroke volume through the aqueduct, mm^3; unset: the published mean."
    )
    subarachnoid_ul: Range | None = Field(
        None, description="Stroke volume around the brain at the neck, mm^3; unset: published."
    )
    net_ml_min: Range = Field(
        (0.0, 0.0), description="Net flow through the aqueduct, positive upwards."
    )
    aqueduct_lag_deg: float | None = Field(
        None, description="Delay behind the arteries in the ventricles; unset: published."
    )
    lags_deg: Range | None = Field(
        None, description="Delays around the brain, at the neck and before the pons."
    )
    rr_ms: float = Field(870.0, gt=0, description="Length of the beat.")
    aqueduct_mm: Range | None = Field(
        None, description="Diameter of an aqueduct to draw, which a patient lacks; unset: none."
    )
    fourth_ventricle: bool = Field(
        False, description="Draw the fourth ventricle, which a patient lacks."
    )
    slice_z_mm: float = Field(
        0.0,
        description="Height of the one slice from the reference; away from it the large vessels are not drawn.",
    )
    breath: ScannerTwinCsfBreathSchema | None = Field(
        None, description="What breathing adds; unset: nothing."
    )

    @model_validator(mode="after")
    def ordered(self) -> ScannerTwinCsfSchema:
        for name, least in (("aqueduct_ul", 0), ("subarachnoid_ul", 0), ("aqueduct_mm", None)):
            value = getattr(self, name)
            if value is not None and not (value[0] > 0 if least is None else value[0] >= least):
                raise ValueError(f"{_KEY}.{name}: too small: {value}")
        for name in ("aqueduct_ul", "subarachnoid_ul", "aqueduct_mm", "net_ml_min"):
            value = getattr(self, name)
            if value is not None and value[0] > value[1]:
                raise ValueError(f"{_KEY}.{name} needs low <= high, got {value}")
        return self


def leaves_reference(row: Any) -> bool:
    """Whether the one slice of the ``phase_contrast`` block ``row`` is away from the reference."""
    return row.csf is not None and row.csf.slice_z_mm != 0


def csf_heights() -> dict[str, tuple[float, float]]:
    """From where to where, mm, the library draws each option that adds a structure."""
    flow = extension_submodule(_KEY, "csf_flow", ("AQUEDUCT_MM",))
    middle, (_, _, half) = extension_submodule(_KEY, "csf_slab", ("FOURTH_MM",)).FOURTH_MM
    return {"aqueduct_mm": flow.AQUEDUCT_MM, "fourth_ventricle": (middle - half, middle + half)}


def _beside(config: Any, row: Any) -> list[str]:
    """What the vessels of ``row`` are told although none flows."""
    names = ("speed_scale", "speeds", "jet", "vessel_physics", "cerebral_vessels", "inflow")
    out = changed(row, names)
    if row.volume is None:
        for name in ("susceptibility", "generators"):  # those of the reference slice
            out += [f"scanner_twin.{name}"] if getattr(config, name) else []
    return out


def check_csf(config: Any) -> None:
    """Refuse by name what the CSF of a scan has no model of, and a structure outside the slices."""
    row = config.phase_contrast
    if row is None or (csf := row.csf) is None:
        return
    if other := sorted({p.split("/")[0] for p in config.patients} - {"brain"}):
        raise ValueError(f"{_KEY} is of a brain, not of {other}")
    if row.heart_phases == 1:
        raise ValueError(
            f"{_KEY} moves back and forth over a beat, nothing on average: needs heart_phases above 1"
        )
    if row.volume is not None and leaves_reference(row):
        raise ValueError(f"{_KEY}.slice_z_mm is of one slice; a slab is centred on the reference")
    rests = row.volume is not None or leaves_reference(row)
    if rests and (found := _beside(config, row)):
        where = "in a slab, where the blood rests" if row.volume else "with slice_z_mm"
        raise ValueError(f"{_KEY}: phase_contrast is not read {where} with {', '.join(found)}")
    _check_structures(config, row, csf)


def _check_structures(config: Any, row: Any, csf: Any) -> None:
    heights = [csf.slice_z_mm]
    if (slab := row.volume) is not None:
        count, step = slab.partitions * slab.layers_per_partition, slab.slice_mm
        heights = [(i - count // 2) * step / slab.layers_per_partition for i in range(count)]
    for name, (low, high) in (
        csf_heights().items() if csf.aqueduct_mm or csf.fourth_ventricle else ()
    ):
        if getattr(csf, name) and not any(low < z < high for z in heights):
            raise ValueError(
                f"{_KEY}.{name} lies from {low:g} to {high:g} mm and the scan from {heights[0]:g} to "
                f"{heights[-1]:g} mm: move slice_z_mm, or take a slab that reaches there"
            )
    if csf.aqueduct_mm is None:
        return
    cell = cell_mm(config, "brain")
    if cell > csf.aqueduct_mm[0] / 2:
        raise ValueError(
            f"{_KEY}.aqueduct_mm: cells of {cell:.3g} mm, half a pixel, cannot hold {csf.aqueduct_mm[0]:g} mm: "
            "raise scanner_twin.matrix or lower fov_mm"
        )
