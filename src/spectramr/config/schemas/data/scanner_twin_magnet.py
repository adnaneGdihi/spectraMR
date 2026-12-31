"""``data.scanner_twin.scanners.*``: a permanent magnet, the adjustments before a scan and coil maps of a
field solver."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from spectramr.config.schemas.data.scanner_twin_ask import ask
from spectramr.config.schemas.data.scanner_twin_options import LATE

__all__ = ["MagnetSchema", "PassiveShimSchema", "PrescanSchema", "SolverSchema", "check_magnet", "halbach_of"]

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True, allow_inf_nan=False)


class PassiveShimSchema(BaseModel):
    """A tray of small magnets in the bore, fitted to the array that the seed draws."""

    model_config = _FROZEN

    radius_mm: float = Field(135.0, description="Radius of the tray.")
    length_mm: float = Field(440.0, description="Length of the tray.")
    rings: int = Field(9, description="Rings of shim magnets.")
    magnets: int = Field(24, description="Shim magnets of a ring.")
    sphere_mm: float = Field(100.0, description="Radius of the sphere that the shim is fitted over.")
    largest: float = Field(0.5, description="The strongest shim magnet, over one of the array.")
    step: float = Field(0.0, description="Grading of their strengths; 0: any strength.")


class MagnetSchema(BaseModel):
    """A Halbach array of small magnets around a bore along z. Its field map is that of the sum of
    their dipoles, scaled to the field of the scanner."""

    model_config = _FROZEN

    radius_mm: float = Field(155.0, description="Radius of the magnets.")
    length_mm: float = Field(500.0, description="Length of the array.")
    rings: int = Field(23, description="Rings of magnets.")
    magnets: int = Field(50, description="Magnets of a ring.")
    strength_spread: float = Field(
        0.0, description="Relative standard deviation of the strengths, drawn with the coils' seed."
    )
    angle_spread_deg: float = Field(
        0.0, description="Standard deviation of the directions, drawn with the coils' seed."
    )
    ppm_per_c: float = Field(-1400.0, description="Change of the field with temperature (NdFeB).")
    warmer_c: float = Field(
        0.0, description="Degrees above the temperature that the scanner is tuned at."
    )
    shim: PassiveShimSchema | None = Field(
        None,
        description="Shim magnets in the bore; {} takes the library's tray. Unset: the bare array.",
        json_schema_extra=LATE,
    )


class PrescanSchema(BaseModel):
    """What the scanner adjusts on the patient before the scans, with the errors it makes."""

    model_config = _FROZEN

    shim_order: int | None = Field(
        None,
        description="0: centre frequency; 1: gradients too; 2: second order too. Unset: no shim.",
    )
    map_error_hz: float = Field(
        0.0, description="Noise of the field map that the shim is fitted to."
    )
    max_shim_hz: float | None = Field(
        None, description="The most that a shim gives at radius_mm; unset: no limit."
    )
    radius_mm: float = Field(100.0, description="Reference radius of max_shim_hz.")
    calibrate_flip: bool = Field(False, description="Set the mean flip angle to the nominal one.")
    flip_error: float = Field(0.0, description="Relative error of that calibration.")
    gain_error: float = Field(0.0, description="Relative error of the receiver gain.")


class SolverSchema(BaseModel):
    """Coil maps of an electromagnetic solver, in an ``.npz`` that ``spectramr_io.solver_maps`` reads."""

    model_config = _FROZEN

    file: str = Field(description="Path of the .npz.")
    conjugate: bool = Field(False, description="The solver's time factor is exp(-i w t).")
    transmit: bool = Field(
        False, description="Take the transmit field from the file too (b1_plus)."
    )


def halbach_of(row: MagnetSchema, seed: int, key: str = "scanner_twin.scanners.*.magnet") -> Any:
    """The library's ``HalbachMagnet`` of ``row``, its magnets scattered by ``seed``."""
    given, shim = row.model_dump(exclude={"warmer_c", "shim"}), row.shim
    if shim is not None:
        given["shim"] = ask(
            f"{key}.shim", "passive_shim", ("PassiveShim",), lambda m: m.PassiveShim(**shim.model_dump())
        )
    return ask(key, "halbach_magnet", ("HalbachMagnet",), lambda m: m.HalbachMagnet(**given, seed=seed))


def _check_halbach(key: str, scanner: Any) -> None:
    row = scanner.magnet
    if scanner.b0_axis == "z":
        raise ValueError(f"{key} has its field across the bore: set b0_axis to x or y")
    warming = scanner.errors and scanner.errors.line_terms and scanner.errors.line_terms.warming
    if warming and warming.ppm_per_c != row.ppm_per_c:
        raise ValueError(f"{key}.ppm_per_c is not that of errors.line_terms.warming")
    halbach_of(row, 0, key)


def _check_prescan(config: Any, key: str, scanner: Any) -> None:
    row = scanner.prescan
    if row == PrescanSchema():
        raise ValueError(f"{key} adjusts nothing: give shim_order, calibrate_flip or gain_error")
    if row.gain_error and scanner.digitiser is None:
        raise ValueError(f"{key}.gain_error acts on a digitiser, and the scanner has none")
    if row.max_shim_hz is not None and not row.shim_order:
        raise ValueError(f"{key}.max_shim_hz is read with shim_order 1 or 2")
    if row.max_shim_hz is not None and config.susceptibility and config.susceptibility_shim:
        raise ValueError(
            f"{key}.max_shim_hz: susceptibility_shim {config.susceptibility_shim} shims without a "
            "limit before it: set it to 0"
        )
    ask(key, "prescan", ("Prescan",), lambda m: m.Prescan(**row.model_dump(), seed=0))


def check_magnet(config: Any) -> None:
    """Refuse a magnet or an adjustment that the library or the rest of the scanner has no use for."""
    for name, scanner in config.scanners.items():
        key = f"scanner_twin.scanners.{name}"
        if scanner.magnet is not None:
            _check_halbach(f"{key}.magnet", scanner)
        if scanner.prescan is not None:
            _check_prescan(config, f"{key}.prescan", scanner)
