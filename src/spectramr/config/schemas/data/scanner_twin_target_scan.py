"""``data.scanner_twin.target_scan``: the target is another scan of the same patient, at another field,
as the pairs of a low-field and a high-field scanner are."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

from spectramr.config.schemas.data.scanner_twin_magnetic_tissue import magnetic_field
from spectramr.config.schemas.data.scanner_twin_options import LATE

__all__ = ["ScannerTwinTargetScanSchema", "TargetScan", "check_target_scan"]


class ScannerTwinTargetScanSchema(BaseModel):
    """The scanner and protocols of the target. It is fully sampled and noise-free, with uniform B0
    and B1+ and no receive shading."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    field_t: float = Field(gt=0, description="Field strength of the target scan.")
    protocol_for: dict[str, str] = Field(
        min_length=1,
        description="Protocol of the input to that of its target; both are named in protocols.",
    )
    intensity_quantile: float = Field(
        0.99,
        gt=0,
        le=1,
        description="Input and target are each divided by this quantile of their own image: the "
        "signals of two fields share no unit.",
    )


TargetScan = Annotated[
    ScannerTwinTargetScanSchema | None,
    Field(
        description="item: scan: the target is another scan of the patient, at another field; unset: "
        "the full version of the input scan.",
        json_schema_extra=LATE,
    ),
]


def check_target_scan(config: Any) -> None:
    """Refuse a target scan no item takes, and what its clean second scanner does not have."""
    if (row := config.target_scan) is None:
        return
    where = "scanner_twin.target_scan"
    if other := sorted({p for p in config.patients if p.split("/")[0] != "brain"}):
        raise ValueError(f"{where} scans simulated brains, got patients {other}")
    played = {name for names in config.protocol_of.values() for name in names}
    if missing := sorted(played - set(row.protocol_for)):
        raise ValueError(f"{where}.protocol_for names no target for {missing}")
    if unused := sorted(set(row.protocol_for) - played):
        raise ValueError(f"{where}.protocol_for names {unused}, which protocol_of does not play")
    if unknown := sorted(set(row.protocol_for.values()) - set(config.protocols)):
        raise ValueError(f"{where}.protocol_for names unknown protocols {unknown}")
    refused = {
        "measured": config.measured is not None,
        "scan": config.scan is not None,
        "physiology": config.physiology is not None,
        "corrects": config.corrects is not None,
        "protocols.*.target_averages": any(
            config.protocols[p].target_averages is not None for p in played
        ),
        "scanners.*.target_scanner: ideal": any(
            s.target_scanner == "ideal" for s in config.scanners.values()
        ),
        "scanners.*.target_receive: uniform": any(
            s.target_receive == "uniform" for s in config.scanners.values()
        ),
        # These add a field error to every scanner, the clean one included.
        "susceptibility": bool(config.susceptibility),
        "magnetic_tissue.field": magnetic_field(config),
        "susceptibility_dephasing": bool(config.susceptibility_dephasing),
        "a target protocol with draw": any(
            config.protocols[p].draw is not None for p in row.protocol_for.values()
        ),
    }
    if found := [name for name, used in refused.items() if used]:
        raise ValueError(f"{where} does not combine with {found}")
