"""``data.scanner_twin.quantity``: the scan of ``item: quantity``, a nucleus other than the proton or a
quantity of the tissue, and the map a network learns from it. SIMULATED."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated, Any, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from spectramr.config.schemas.data.scanner_twin_patient_options import BREATHED
from spectramr.config.schemas.data.scanner_twin_quantity_ask import ask_library
from spectramr.config.schemas.data.scanner_twin_quantity_scans import (
    CarbonScanSchema,
    ElastographyScanSchema,
    FluorineScanSchema,
    SodiumScanSchema,
    T1rhoScanSchema,
    ThermometryScanSchema,
    VentilationScanSchema,
    XenonScanSchema,
)
from spectramr.config.schemas.data.scanner_twin_quantity_spectra import SpectraScanSchema

__all__ = ["QUANTITIES", "ScannerTwinQuantitySchema", "check_quantity", "lines_drawn"]

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)
_CARTESIAN = ("spin_echo", "gradient_echo", "fast_spin_echo", "echo_planar", "spin_echo_planar")
#: The options of a protocol that the library's own sequence of a scan does not take.
_LIMITS = ("max_grad_mt_m", "max_slew_t_m_s", "min_amplitude", "dummies", "rf_spoil_deg")


class _QuantityRow(NamedTuple):
    """What one ``scan.kind`` is made of; the library's calls are in ``core.quantity_scan``."""

    #: The maps that can be the target.
    maps: tuple[str, ...]
    families: tuple[str, ...]
    #: Where the values of the tissue come from.
    table: str
    anatomies: tuple[str, ...] | None = None
    #: Protocol fields that must stay at their default, for nothing would read them.
    unread: tuple[str, ...] = ()
    #: Protocol fields with the one value the scan is simulated with.
    fixed: Mapping[str, Any] = MappingProxyType({})
    #: The item holds spectra: no image, no lines and no series.
    spectra: bool = False


QUANTITIES: dict[str, _QuantityRow] = {
    "sodium": _QuantityRow(("sodium_mm",), _CARTESIAN, "sodium.VALUES"),
    # Each excitation takes all the magnetisation that its own lock left.
    "t1rho": _QuantityRow(
        ("t1rho_ms",), ("gradient_echo", "echo_planar"), "t1rho.T1RHO", fixed={"flip_deg": 90.0}
    ),
    "elastography": _QuantityRow(
        ("storage_pa", "loss_pa"), ("gradient_echo",), "tissue_stiffness.TABLE"
    ),
    "thermometry": _QuantityRow(
        ("temperature_change",), ("gradient_echo",), "tissue_heating.THERMAL"
    ),
    "carbon": _QuantityRow(
        ("kpl",), ("echo_planar",), "hyperpolarised_carbon.RATES",
        unread=(*_LIMITS, "flip_deg", "pulse_ms"),
    ),
    "xenon": _QuantityRow(
        ("ventilation", "barrier_to_gas", "blood_to_gas"), ("gradient_echo",), "lung_xenon",
        BREATHED, _LIMITS, {"ideal_spoiling": True},
    ),
    "ventilation": _QuantityRow(
        ("ventilation",), ("gradient_echo", "spin_echo"), "lung_breath.LungBreath", BREATHED,
    ),
    "fluorine": _QuantityRow(
        ("fluorine_mm",), ("gradient_echo",), "fluorine", unread=("min_amplitude",)
    ),
    "spectra": _QuantityRow(
        (), ("spin_echo", "gradient_echo"), "metabolites, phosphorus and deuterium",
        unread=(*_LIMITS, "pulse_ms", "ideal_spoiling"), spectra=True,
    ),
}  # fmt: skip


class ScannerTwinQuantitySchema(BaseModel):
    """The scan and what is learned from it."""

    model_config = _FROZEN

    scan: Annotated[
        SodiumScanSchema
        | T1rhoScanSchema
        | ElastographyScanSchema
        | ThermometryScanSchema
        | CarbonScanSchema
        | XenonScanSchema
        | VentilationScanSchema
        | FluorineScanSchema
        | SpectraScanSchema,
        Field(discriminator="kind"),
    ]
    target: str = Field(
        description="series: the images, noise-free and fully sampled; or one map of the scan, in its "
        "own unit. Spectra have concentrations alone.",
    )
    line_sampling: Literal["same", "per_image"] = Field(
        "same", description="Lines of the images: the same ones, or drawn for each image."
    )


def lines_drawn(scanner: Any) -> bool:
    """Whether some item of the preset leaves out lines, and all choose them at random."""
    return scanner.line_pattern == "random" and scanner.acceleration > 1


def _check_target(row: ScannerTwinQuantitySchema, facts: _QuantityRow) -> None:
    allowed = ("concentrations",) if facts.spectra else ("series", *facts.maps)
    if row.target not in allowed:
        raise ValueError(
            f"scanner_twin.quantity.target must be one of {allowed} for scan.kind: {row.scan.kind}, "
            f"got {row.target!r}"
        )
    if row.target == "series" and getattr(row.scan, "drift_hz", 0.0):
        raise ValueError(
            "scanner_twin.quantity.scan.drift_hz is an error of a map: target: series has no drift"
        )


def _check_protocols(config: Any, facts: _QuantityRow) -> None:
    kind = config.quantity.scan.kind
    for name, p in config.protocols.items():
        where = f"scanner_twin.protocols.{name} (item: quantity, scan.kind: {kind})"
        if p.file is not None or p.family not in facts.families:
            raise ValueError(
                f"{where} must be of family {', '.join(facts.families)}, got {p.family}"
            )
        fields = type(p).model_fields
        if found := [k for k in facts.unread if getattr(p, k) != fields[k].default]:
            raise ValueError(f"{where} does not read {found}: the library writes its sequence")
        for key, value in facts.fixed.items():
            if getattr(p, key) != value:
                raise ValueError(f"{where} needs {key}: {value}, got {getattr(p, key)}")


def _check_readout(config: Any) -> None:
    """The spectra: one kind of readout goes with one family, and every encode is measured."""
    scan = config.quantity.scan
    echo = scan.readout.kind in ("press", "mega_press")
    if scan.readout.kind == "mega_press" and scan.voxel is None:
        raise ValueError(
            "scanner_twin.quantity.scan.readout: mega_press edits one voxel: set voxel"
        )
    wanted = "spin_echo" if echo else "gradient_echo"
    if wrong := [n for n, p in config.protocols.items() if p.family != wanted]:
        raise ValueError(
            f"scanner_twin.quantity.scan.readout: {scan.readout.kind} is timed by a {wanted}, "
            f"protocols {wrong} are not one"
        )
    if fast := [n for n, s in config.scanners.items() if s.acceleration > 1]:
        raise ValueError(
            f"scanner_twin.scanners {fast}: spectra measure every encode, acceleration: 1"
        )


def _unsimulated(config: Any) -> list[str]:
    """What the scan is not simulated with and the table of item kinds does not name."""
    out = {
        "scan_sum": config.scan_sum != "auto",
        "play_sum": config.play_sum is not None,
        "blood_outflow": not config.blood_outflow,
        "quantity.line_sampling: per_image": config.quantity.line_sampling == "per_image"
        and not all(map(lines_drawn, config.scanners.values())),
    }
    return [name for name, on in out.items() if on]


def check_quantity(config: Any) -> None:
    """Refuse a target the scan does not define, what the item does not read and, by asking it, what
    ``spectramr_io`` does not simulate."""
    if (row := config.quantity) is None:
        return
    facts, where = QUANTITIES[row.scan.kind], "scanner_twin (item: quantity)"
    _check_target(row, facts)
    if config.corrects is None:
        raise ValueError(
            f"{where}: scanner_twin.corrects must name what the target lacks: noise, and "
            "undersampling where lines are left out"
        )
    if found := _unsimulated(config):
        raise ValueError(
            f"{where} is not simulated with scanner_twin.{', scanner_twin.'.join(found)}"
        )
    anatomies = {name.split("/")[0] for name in config.patients}
    if facts.anatomies and (other := sorted(anatomies - set(facts.anatomies))):
        raise ValueError(
            f"{where}: scan.kind: {row.scan.kind} images {facts.anatomies}, not {other}"
        )
    _check_protocols(config, facts)
    if facts.spectra:
        _check_readout(config)
    ask_library(config)
