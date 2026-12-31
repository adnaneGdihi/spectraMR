"""The physics of patient and play that every item of ``data.scanner_twin`` shares."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from spectramr.config.schemas.data.scanner_twin_fibres import FibresSchema
from spectramr.config.schemas.data.scanner_twin_heart import ScannerTwinHeartFunctionSchema
from spectramr.config.schemas.data.scanner_twin_options import LATE
from spectramr.config.schemas.data.scanner_twin_patient_field import PatientField
from spectramr.config.schemas.data.scanner_twin_physiology import (
    ScannerTwinBloodFlowSchema,
    ScannerTwinPhysiologySchema,
)
from spectramr.config.schemas.data.scanner_twin_spin import ScannerTwinSpinPhysicsSchema
from spectramr.config.schemas.data.scanner_twin_tissue import ScannerTwinIvimSchema

__all__ = ["ScannerTwinPhysicsSchema"]


class ScannerTwinPhysicsSchema(BaseModel):
    """Fields of ``data.scanner_twin``: motion, blood, field and diffusion of the patient, and how a scan is summed."""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    physiology: ScannerTwinPhysiologySchema | None = Field(
        None, description="Breathing and heartbeat in the input scan; None: a still patient.")  # fmt: skip
    heart_function: dict[str, ScannerTwinHeartFunctionSchema] | None = Field(
        None, json_schema_extra=LATE,
        description="Pumping and wall motion per heart class or class prefix; unset: healthy pumping.")  # fmt: skip
    susceptibility: bool = Field(False, description="Add the off-resonance of the patient's gas.")
    susceptibility_dephasing: bool = Field(
        False, description="Lose the signal that field dephases inside a voxel (T2* near gas)."
    )
    susceptibility_shim: int = Field(
        2, ge=0, le=2,
        description="Order of the polynomial in x and y that the shim takes out of that field.",
        json_schema_extra=LATE,
    )  # fmt: skip
    patient_field: PatientField = None
    r2_prime: dict[str, float] | Literal["published", "assumed", "off"] | None = Field(
        None,
        description="Reversible dephasing of brain tissue in played scans, 1/s at 3 T per tissue; a "
        "tissue not named, and {}, take the library's assumed values. A name holds for every scan and "
        "anatomy: published (measured T2* at the field), assumed or off. Unset: published for item: "
        "series, which takes a name alone, and for brains with a gradient echo from 0.5 to 7 T; else off.",
        json_schema_extra=LATE,
    )
    blood_flow: ScannerTwinBloodFlowSchema | None = Field(
        None, description="Flowing blood: inflow and velocity phase (heart, abdomen)."
    )
    ivim: ScannerTwinIvimSchema | None = Field(
        None, description="A blood pool moving in each voxel, seen by diffusion-weighted scans."
    )
    diffusion_tensor: bool = Field(
        False, description="Anisotropic diffusion: a tensor field per patient, read along b_axis."
    )
    spin_physics: ScannerTwinSpinPhysicsSchema | None = Field(
        None,
        description="Pools that exchange, labelled blood, and blood or a patient that moves while the "
        "pulses act.",
        json_schema_extra=LATE,
    )
    fibres: FibresSchema | None = Field(
        None, description="Crossing fibres and kurtosis, read along b_axis.", json_schema_extra=LATE)  # fmt: skip
    blood_outflow: bool = Field(
        True, description="Darken the blood that leaves the slice of a spin echo (heart, abdomen)."
    )
    scan_sum: Literal["auto", "separable"] = Field(
        "auto",
        description="separable: every line of a spin echo takes one signal per cell.",
        json_schema_extra=LATE,
    )
    fat_spectrum: bool = Field(
        False,
        description="Fat with the six lines of its spectrum, in input and target, a play for each.",
        json_schema_extra=LATE,
    )
    phase_encode_axis: Literal[-2, -1] = Field(
        -2,
        description="Dim of the k-space the lines step along; -1: x is encoded and y is read.",
        json_schema_extra=LATE,
    )
    play_sum: Literal["cells", "tissues", "shared"] | None = Field(
        None,
        description="tissues: played scans follow the magnetisation once per tissue, not per cell. "
        "shared: item: series plays its regions and head poses together. Unset: shared for item: "
        "series, cells for every other.",
        json_schema_extra=LATE,
    )
