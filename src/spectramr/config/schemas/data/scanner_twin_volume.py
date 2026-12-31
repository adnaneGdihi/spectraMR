"""``data.scanner_twin.volume``: the slab of ``item: volume`` and how it is imaged."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from spectramr.config.schemas.data.scanner_twin_families import SLAB_FAMILIES
from spectramr.config.schemas.data.scanner_twin_options import LATE

__all__ = ["ScannerTwinFlowVolumeSchema", "ScannerTwinVolumeSchema", "check_volume", "slab_ends_mm", "slab_of"]


class ScannerTwinVolumeSchema(BaseModel):
    """A 3-D encoded slab; the preset's acceleration and center_fraction undersample ky-kz."""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    partitions: int = Field(32, ge=4, description="Partitions along z, an even number.")
    slice_mm: float = Field(3.0, gt=0, description="Thickness of one partition.")
    imaging: Literal["closed_form", "engine"] = Field(
        "closed_form",
        description="closed_form: the steady state and a Fourier sum, with every scanner error. "
        "engine: the sequence engine, minutes a scan at a short TR.",
    )

    @field_validator("partitions")
    @classmethod
    def even(cls, value: int) -> int:
        if value % 2:
            raise ValueError(f"scanner_twin.volume.partitions must be even, got {value}")
        return value


class ScannerTwinFlowVolumeSchema(ScannerTwinVolumeSchema):
    """The slab of a velocity-encoded scan over the heart phases."""

    readout_stride: int = Field(
        1,
        ge=1,
        description="A training step reconstructs every k-th readout position, from an offset that "
        "moves by one each step; validation takes all, in k parts. Lowers the memory of a step.",
    )
    layers_per_partition: int = Field(
        1,
        ge=1,
        le=8,
        description="Layers of the simulated tissue in one partition, for arteries thinner than it.",
        json_schema_extra=LATE,
    )


def slab_of(config: Any) -> Any:
    """The slab a scan of ``config`` images, whichever kind declares it; None for slices."""
    flow = config.phase_contrast
    return config.volume or (flow and flow.volume)


def slab_ends_mm(slab: Any) -> tuple[float, float]:
    """The faces of ``slab``, whose partition ``partitions // 2`` is centred at 0."""
    low = -(slab.partitions // 2 + 0.5) * slab.slice_mm
    return low, low + slab.partitions * slab.slice_mm


def _check_trains(config: Any) -> None:
    """The library's closed form of a fast spin echo takes no nonlinear or concomitant fields and no slice
    profile."""
    used = {name for names in config.protocol_of.values() for name in names}
    if config.volume.imaging != "closed_form" or not any(
        config.protocols[n].family == "fast_spin_echo" for n in used if n in config.protocols
    ):
        return
    for name, scanner in config.scanners.items():
        errors = scanner.errors
        wrong = ["concomitant"] if scanner.concomitant else []
        if errors is not None:
            wrong += ["errors.gradient_nonlinearity"] if errors.gradient_nonlinearity else []
            wrong += ["errors.slice_profile"] if errors.slice_profile != "uniform" else []
        if wrong:
            raise ValueError(
                f"scanner_twin.scanners.{name}.{wrong[0]} is not in the closed form of a 3-D fast "
                "spin echo; volume.imaging: engine plays it"
            )


def check_volume(config: Any) -> None:
    """Refuse what the declared ``imaging`` does not read."""
    if config.volume is None:
        return
    _check_trains(config)
    for name, row in config.protocols.items():
        default = type(row).model_fields["min_amplitude"].default
        if config.volume.imaging == "engine":
            continue
        unread = {
            "min_amplitude": row.min_amplitude != default,
            f"family: {row.family}": row.family in SLAB_FAMILIES,
            "sequence": bool(row.sequence),
        }
        if used := [knob for knob, on in unread.items() if on]:
            raise ValueError(
                f"scanner_twin.protocols.{name}.{used[0]} is not read by volume.imaging: closed_form"
            )
