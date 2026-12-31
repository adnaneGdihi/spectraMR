"""``data.scanner_twin.saturation``: the magnetisation transfer pair or CEST offset series of ``item:
saturation``. SIMULATED; the pool values, their sources and assumptions are those of
``spectramr_io.tissue_pools``, which this module asks and never restates."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from spectramr.config.schemas.data.scanner_twin_draw import drawn_extremes
from spectramr.config.schemas.data.scanner_twin_head_motion import ScannerTwinHeadMotionSchema
from spectramr.config.schemas.data.scanner_twin_options import LATE
from spectramr.config.schemas.data.scanner_twin_saturation_ask import ask_library
from spectramr.config.schemas.data.scanner_twin_saturation_draw import (
    SaturationDrawSchema,
    check_saturation_draw,
)
from spectramr.config.schemas.data.scanner_twin_saturation_vary import (
    PoolValuesSchema,
    check_pool_values,
)

__all__ = [
    "MAPS",
    "ScannerTwinCestSchema",
    "ScannerTwinMtSchema",
    "ScannerTwinSaturationSchema",
    "ScannerTwinSaturationTrainSchema",
    "check_saturation",
    "held_by_target",
]

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)
#: The targets that are one map, to the scan that defines each; None: any.
MAPS: dict[str, str | None] = {
    "mt_ratio": "magnetisation_transfer",
    "asymmetry": "cest",
    "bound_fraction": None,
}
#: What only the input scan has, whatever the target.
_INPUT_ALONE = ("noise", "undersampling", "digitiser")
#: Nearest to water the image that divides the asymmetry may be: closer in, the train saturates water
#: itself and the quotient has no bound.
_REFERENCE_PPM = 20.0


class ScannerTwinMtSchema(BaseModel):
    """Two images, without and with the train."""

    model_config = _FROZEN

    kind: Literal["magnetisation_transfer"]
    offset_hz: float = Field(description="Offset of the train from the water line, Hz.")

    @property
    def images(self) -> int:
        return 2


class ScannerTwinCestSchema(BaseModel):
    """One image per offset, in this order."""

    model_config = _FROZEN

    kind: Literal["cest"]
    offsets_ppm: tuple[float, ...] = Field(
        min_length=2,
        description="Offsets of the train from the water line, positive downfield (amide at 3.5).",
    )

    @property
    def images(self) -> int:
        return len(self.offsets_ppm)

    def image_at(self, ppm: float) -> int:
        """The last image at ``ppm``: of repeated ones, the one nearest to the steady state."""
        return max(i for i, offset in enumerate(self.offsets_ppm) if offset == ppm)


class ScannerTwinSaturationTrainSchema(BaseModel):
    """The pulses before each excitation; ``spectramr_io`` checks that they fit the TR."""

    model_config = _FROZEN

    b1_ut: float = Field(gt=0, description="Root mean square over one pulse, microtesla.")
    pulse_ms: float = Field(gt=0, description="Length of a pulse.")
    pulses: int = Field(1, ge=1, description="Pulses per train.")
    gap_ms: float = Field(0.0, ge=0, description="Time between the pulses.")
    shape: Literal["block", "gaussian"] = Field("block", description="Shape of a pulse.")
    delay_ms: float = Field(0.0, ge=0, description="Time from the train to the excitation.")


class ScannerTwinSaturationSchema(PoolValuesSchema):
    """The scan, its exchanging pools and what a network learns from it."""

    model_config = _FROZEN

    scan: Annotated[ScannerTwinMtSchema | ScannerTwinCestSchema, Field(discriminator="kind")]
    train: ScannerTwinSaturationTrainSchema
    target: Literal["series", "mt_ratio", "asymmetry", "bound_fraction"] = Field(
        description="series: the images, noise-free and fully sampled. mt_ratio: 1 - S / S0. "
        "asymmetry: (S(-d) - S(+d)) / S(reference_ppm). bound_fraction: the bound pool's share of "
        "the protons."
    )
    asymmetry_ppm: float | None = Field(
        None, gt=0, description="d of the asymmetry; -d and +d must be offsets of the scan."
    )
    reference_ppm: float | None = Field(
        None, description="The offset of the scan whose image divides the asymmetry."
    )
    line_sampling: Literal["same", "per_image"] = Field(
        "same", description="Lines of the images: the same ones, or drawn for each image."
    )
    draw: SaturationDrawSchema | None = Field(
        None, description="Ranges drawn per item; unset: the values above.", json_schema_extra=LATE
    )
    motion: ScannerTwinHeadMotionSchema | None = Field(
        None, description="Head motion between the images; unset: still.", json_schema_extra=LATE
    )


def held_by_target(config: Any, name: str) -> bool:
    """Whether the target of ``saturation`` or ``quantity`` has the degradation ``name`` too. A map is of
    the patient and the protocol, so it has none of the scanner's errors."""
    if (config.saturation or config.quantity).target != "series" or name in _INPUT_ALONE:
        return False
    return name not in config.corrects


def _check_target(row: ScannerTwinSaturationSchema) -> None:
    key = "scanner_twin.saturation"
    if (needs := MAPS.get(row.target)) is not None and row.scan.kind != needs:
        raise ValueError(f"{key}.target: {row.target} is formed of scan.kind: {needs}")
    unread = [n for n in ("asymmetry_ppm", "reference_ppm") if getattr(row, n) is not None]
    if row.target != "asymmetry":
        if unread:
            raise ValueError(f"{key}: {unread} are read by target: asymmetry alone")
        return
    d, reference = row.asymmetry_ppm, row.reference_ppm
    if d is None or reference is None:
        raise ValueError(f"{key}.target: asymmetry needs asymmetry_ppm and reference_ppm")
    offsets = row.scan.offsets_ppm if isinstance(row.scan, ScannerTwinCestSchema) else ()
    if missing := [v for v in (-d, d, reference) if v not in offsets]:
        raise ValueError(f"{key}.scan.offsets_ppm must hold {missing} for target: asymmetry")
    if abs(reference) == d:
        raise ValueError(f"{key}.reference_ppm must differ from both sides of the asymmetry")
    if abs(reference) < _REFERENCE_PPM:
        raise ValueError(
            f"{key}.reference_ppm must be {_REFERENCE_PPM:g} ppm or more from the water line, got "
            f"{reference:g}"
        )


def _unsimulated(config: Any) -> list[str]:
    """What the scan is not simulated with and the table of item kinds does not name."""
    out = {
        "scan_sum": config.scan_sum != "auto",
        "blood_outflow": not config.blood_outflow,
    }
    for name, scanner in config.scanners.items():
        errors = scanner.errors
        if errors is not None:
            key = f"scanners.{name}.errors"
            out[f"{key}.motion"] = errors.motion is not None
            out[f"{key}.slice_profile"] = errors.slice_profile != "uniform"
    return [name for name, on in out.items() if on]


def _check_first_image(config: Any) -> None:
    """An echo-planar series starts from equilibrium, so its first image is brighter than the same
    offset later on and would leave that difference in the asymmetry."""
    row, d = config.saturation, config.saturation.asymmetry_ppm
    if d is None or 0 not in (row.scan.image_at(-d), row.scan.image_at(d)):
        return
    if found := [n for n, p in config.protocols.items() if p.family == "echo_planar"]:
        raise ValueError(
            f"scanner_twin.saturation.scan.offsets_ppm must not start with -{d:g} or {d:g} for "
            f"target: asymmetry with the echo_planar protocols {found}: the first image is not in "
            "the steady state. Put reference_ppm first"
        )


def _draws_lines(scanner: Any) -> bool:
    """Whether some item of the preset leaves out lines, and all choose them at random."""
    patterns = (scanner.draw and scanner.draw.line_pattern) or [scanner.line_pattern]
    return set(patterns) == {"random"} and drawn_extremes(scanner)[0].acceleration > 1


def check_saturation(config: Any) -> None:
    """Refuse a target the scan does not define, what the item does not read and, by asking it, what
    ``spectramr_io`` does not simulate."""
    if (row := config.saturation) is None:
        return
    where = "scanner_twin (item: saturation)"
    _check_target(row)
    check_saturation_draw(row)
    if config.corrects is None:
        raise ValueError(
            f"{where}: scanner_twin.corrects must name what the target lacks: noise, and "
            "undersampling where lines are left out"
        )
    if found := _unsimulated(config):
        raise ValueError(
            f"{where} is not simulated with scanner_twin.{', scanner_twin.'.join(found)}"
        )
    for name, p in config.protocols.items():
        if p.family not in ("gradient_echo", "echo_planar") or p.flip_deg is None:
            raise ValueError(
                f"scanner_twin.protocols.{name}: item: saturation reads a gradient_echo or an "
                f"echo_planar with flip_deg, got {p.family} with flip_deg {p.flip_deg}"
            )
    if row.line_sampling == "per_image" and (
        fixed := [n for n, s in config.scanners.items() if not _draws_lines(s)]
    ):
        raise ValueError(
            f"scanner_twin.saturation.line_sampling: per_image draws lines; scanners {fixed} draw none"
        )
    _check_first_image(config)
    check_pool_values(row)
    ask_library(config)
