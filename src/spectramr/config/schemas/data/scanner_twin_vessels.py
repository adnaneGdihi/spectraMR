"""Flowing blood of a slab: ``data.scanner_twin.blood_flow.vessels`` of ``item: volume``, and what
``spectramr_io`` has no model of. SIMULATED; every speed is an ASSUMPTION of
``spectramr_io.vessel_flow``.

A slab takes the blood of each vessel as a tube with one volume flow (``vessel_volume``), not one
velocity for all blood, as the scan of a slice does.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from spectramr.config.schemas.data.scanner_twin_options import LATE
from spectramr.config.schemas.data.scanner_twin_phase_contrast import (
    VESSELS_OF,
    Range,
    ScannerTwinJetSchema,
    ScannerTwinVesselSchema,
    ordered_range,
)
from spectramr.config.schemas.data.scanner_twin_vessel_checks import check_vessels
from spectramr.config.schemas.data.scanner_twin_vessel_physics import (
    ScannerTwinVesselPhysicsSchema,
    check_net_anatomies,
    check_vessel_physics,
    moving_walls,
    narrowed_vessels,
    slab_vessels,
)
from spectramr.config.schemas.data.scanner_twin_volume import slab_ends_mm

__all__ = [
    "SLAB_VESSELS_OF",
    "ScannerTwinSlabVesselsSchema",
    "check_slab_blood",
    "check_slab_vessels",
    "check_throat",
    "lumen_moves",
    "slab_blood",
]

#: The vessels that flow in a slab; the chambers of the heart and the veins of the liver rest.
SLAB_VESSELS_OF: dict[str, tuple[str, ...]] = {
    "heart": ("aorta",),
    "abdomen": ("aorta", "vena_cava"),
    "brain": VESSELS_OF["brain"],
    "neck": (),  # its carotid arteries flow as nets
    "thorax": (),  # so do its great vessels
}


class ScannerTwinSlabVesselsSchema(BaseModel):
    """The speeds of the vessels of a slab and a stenosis, drawn per patient."""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    speed_scale: Range = Field(
        (1.0, 1.0), description="Range of a factor on every speed, drawn per patient."
    )
    speeds: dict[str, ScannerTwinVesselSchema] = Field(
        default_factory=dict,
        description="Speeds of named vessels; the others keep those of spectramr_io.",
    )
    jet: ScannerTwinJetSchema | None = Field(None, description="A stenosis; unset: none.")
    vessel_physics: ScannerTwinVesselPhysicsSchema | None = Field(
        None,
        description="In a slab: vessels that branch, walls that move, turbulence; unset: none.",
        json_schema_extra=LATE,
    )

    @field_validator("speed_scale")
    @classmethod
    def ordered(cls, value: Range) -> Range | None:
        return ordered_range("speed_scale", value)


def slab_blood(config: Any) -> Any:
    """The block that states the vessels of the slab of ``config``; None where no blood flows in
    one."""
    if (flow := config.phase_contrast) is not None:
        drawn = flow.csf is None and flow.flow_field is None
        return flow if flow.volume is not None and drawn else None
    if config.volume is None or config.blood_flow is None:
        return None
    return config.blood_flow.vessels or ScannerTwinSlabVesselsSchema()


def lumen_moves(data: Any) -> bool:
    """Whether the masks of the flow items of a ``data`` block have a phase axis
    (``core.flow_masks``)."""
    twin = data.scanner_twin if data.dataset_type == "scanner_twin" else None
    return twin is not None and moving_walls(slab_blood(twin))


def _unmodelled(config: Any) -> dict[str, bool]:
    """What ``spectramr_io.scanner_flow.check_flow`` refuses beside flowing blood."""
    used = {name for names in config.protocol_of.values() for name in names}
    out = {"physiology": config.physiology is not None}
    for name in sorted(used & set(config.protocols)):
        row = config.protocols[name]
        out[f"protocols.{name}.family: fast_spin_echo"] = row.family == "fast_spin_echo"
        out[f"protocols.{name}.asl"] = row.asl is not None
    for name, scanner in config.scanners.items():
        errors, key = scanner.errors, f"scanners.{name}.errors"
        if errors is not None:
            out |= {
                f"{key}.gradient_nonlinearity": errors.gradient_nonlinearity is not None,
                f"{key}.slice_profile": errors.slice_profile != "uniform",
            }
    return out


def _check_one_velocity(config: Any) -> None:
    """``blood_flow`` states one velocity for a slice and the vessels for a volume."""
    row = config.blood_flow
    if row is None:
        return
    if config.volume is None:
        if row.vessels is not None:
            raise ValueError(
                "scanner_twin.blood_flow.vessels is read by item: volume; a slice takes "
                "systolic_cm_s, diastolic_cm_s and direction"
            )
        return
    fields = type(row).model_fields
    names = ("systolic_cm_s", "diastolic_cm_s", "direction", "phase")
    if unread := [n for n in names if getattr(row, n) != fields[n].default]:
        raise ValueError(
            f"scanner_twin.blood_flow: {unread} state one velocity for a slice; item: volume "
            "reads blood_flow.vessels"
        )


def check_throat(jet: Any, slab: Any, anatomies: list[str], where: str) -> None:
    """Refuse a stenosis above or below ``slab``: the vessel in it would not be narrowed. The way along
    a cerebral vessel depends on the head, so the loader checks that one."""
    if jet is None or jet.centre_mm is None or anatomies == ["brain"]:
        return
    low, high = slab_ends_mm(slab)
    if not low <= jet.centre_mm <= high:
        raise ValueError(
            f"{where}.jet.centre_mm: {jet.centre_mm:g} mm is outside the slab, which reaches from "
            f"{low:g} to {high:g} mm"
        )


def check_slab_vessels(config: Any, row: Any, slab: Any, anatomies: list[str], where: str) -> None:
    """Refuse by name what the vessels of ``row`` cannot be in ``slab``."""
    check_net_anatomies(row, anatomies, where)
    of = slab_vessels(row, SLAB_VESSELS_OF)
    if still := [a for a in anatomies if not of[a]]:
        raise ValueError(f"{where}: the blood of a slab of {still} flows in nets: state vessel_physics.branching")
    check_vessels(row, anatomies, of, where, narrowed_vessels(row, SLAB_VESSELS_OF))
    if not (row.vessel_physics and row.vessel_physics.branching):  # a net is narrowed along its parts
        check_throat(row.jet, slab, anatomies, where)
    check_vessel_physics(config, row, slab, anatomies, of, where)


def check_slab_blood(config: Any) -> None:
    """Refuse a vessel, a stenosis or an option that the flow of a slab does not have."""
    _check_one_velocity(config)
    row = slab_blood(config)
    if row is None or config.phase_contrast is not None:  # that kind names its own block
        return
    where = "scanner_twin.blood_flow.vessels"
    anatomies = sorted({p.split("/")[0] for p in config.patients})
    if other := [a for a in anatomies if a not in SLAB_VESSELS_OF]:
        raise ValueError(
            f"{where}: no vessel runs through a slab of {other}; use {sorted(SLAB_VESSELS_OF)}"
        )
    check_slab_vessels(config, row, config.volume, anatomies, where)
    if row.jet is not None and row.jet.peak_cm_s is not None:
        raise ValueError(
            f"{where}.jet.peak_cm_s: the volume flow through a slab sets the speed of a stenosis"
        )
    if found := [name for name, on in _unmodelled(config).items() if on]:
        raise ValueError(
            "scanner_twin: flowing blood in a volume is not simulated with scanner_twin."
            f"{', scanner_twin.'.join(found)}"
        )
