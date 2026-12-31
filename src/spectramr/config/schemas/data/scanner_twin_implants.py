"""``data.scanner_twin.implants``: a metal implant in the patients of a class. SIMULATED; its shape is an
assumption, and nothing here says whether an implant may enter a scanner."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from spectramr.config.schemas.data.scanner_twin_generators import choice_key, chosen

__all__ = ["ImplantSchema", "ShieldingSchema", "check_implants", "implant_row", "shielded"]

_FROZEN = ConfigDict(extra="forbid", frozen=True)
_KEY = "scanner_twin.implants"


class ShieldingSchema(BaseModel):
    """The transmit field is ``1 - share exp(-d / reach_mm)`` at the distance ``d`` from the metal."""

    model_config = _FROZEN

    share: float = Field(gt=0, lt=1, description="Share of the transmit field lost at the metal.")
    reach_mm: float = Field(gt=0, description="Distance over which the loss falls by e.")


class ImplantSchema(BaseModel):
    """One device of ``spectramr_io.implant_shapes``."""

    model_config = _FROZEN

    kind: Literal["hip", "screw", "aneurysm_clip", "dental_crown", "aneurysm_coil"]
    at_mm: tuple[float, float, float] = Field(
        description="Place (x, y, z) in the patient: x along a row of the image, y down, z along the slices."
    )
    side: Literal["left", "right"] = Field("left", description="The side of the patient it is on.")
    metal: Literal["titanium", "cobalt_chromium", "stainless_steel", "platinum"] | None = Field(
        None, description="The metal of all of it; unset: that of each part of the device."
    )
    rf_shielding: ShieldingSchema | None = Field(
        None, description="Loss of the transmit field near the metal, an assumption; unset: none."
    )


def implant_row(config: Any, patient_class: str) -> tuple[str, ImplantSchema] | None:
    """The longest key that is ``patient_class`` or a prefix of it, and its implant."""
    return chosen(config.implants, patient_class)


def shielded(config: Any) -> bool:
    """Whether an implant changes the transmit field."""
    return any(row.rf_shielding is not None for row in config.implants.values())


def check_implants(config: Any) -> None:
    """Every key names a class of the run, and nothing moves or measures what the metal's field is not
    simulated with."""
    if not config.implants:
        return
    for key in config.implants:
        if not any(choice_key([key], p) for p in config.patients):
            raise ValueError(
                f"{_KEY}.{key}: no patient class of {config.patients} is it or starts with it"
            )
    fitted = [p for p in config.patients if implant_row(config, p)]
    if body := [p for p in fitted if p.startswith("connected_body/")]:
        raise ValueError(f"{_KEY} is placed in one anatomy, not in the cut of {body}")
    if real := [p for p in fitted if p.split("/")[1] in ("measured", "scan")]:
        raise ValueError(f"{_KEY} is placed at a height, which the slices of {real} do not state")
    refused = {
        "physiology": config.physiology is not None,  # the metal would stay where the organ leaves
        "susceptibility_dephasing": config.susceptibility_dephasing,  # one spread per voxel
        "target_scan": config.target_scan is not None,
        # Line by line, the closed form of a slab has no spread of the field in a voxel.
        "volume.imaging: closed_form and scanners.*.errors or concomitant": (
            config.volume is not None
            and config.volume.imaging == "closed_form"
            and any(
                s.played or (s.errors and s.errors.line_terms) for s in config.scanners.values()
            )
        ),
    }
    if found := [name for name, on in refused.items() if on]:
        raise ValueError(f"{_KEY} is not simulated with {found}")
