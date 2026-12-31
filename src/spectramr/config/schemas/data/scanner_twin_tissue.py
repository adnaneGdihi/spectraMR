"""``data.scanner_twin``: what a voxel does beyond its T1, T2, PD and ADC (perfusion pools,
diffusion tensors, labelled blood, contrast uptake) and what each of these needs. All is SIMULATED."""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from spectramr.config.schemas.data.scanner_twin_bold import MEASURED_T
from spectramr.config.schemas.data.scanner_twin_draw_patient import drawn_fields
from spectramr.config.schemas.data.scanner_twin_kinds import ITEM_OPTIONS
from spectramr.config.schemas.data.scanner_twin_labelled import GIVEN
from spectramr.config.schemas.data.scanner_twin_options import LATE
from spectramr.core.native_extension import extension_submodule

__all__ = [
    "GIVEN",
    "ScannerTwinIvimSchema",
    "asl_pairs",
    "check_r2_prime",
    "check_target_protocol",
    "check_tissue",
    "dephasing_source",
    "resolve_dephasing",
]

#: Brains whose maps come from files and name other tissues.


class ScannerTwinIvimSchema(BaseModel):
    """The blood pool of intravoxel incoherent motion; its fraction per tissue is the library's."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    d_star: float = Field(0.01, gt=0, description="Pseudo-diffusion of the blood pool, mm^2/s.")
    fraction: float | None = Field(
        None, ge=0, lt=1, description="Perfusion fraction of every tissue; unset: one per tissue, the "
        "library's.", json_schema_extra=LATE)  # fmt: skip


def asl_pairs(config: Any, anatomy: str) -> tuple[str, str] | None:
    """``(control, label)`` protocols of ``anatomy``; None when neither is in its list."""
    sides = {
        side: [n for n in config.protocol_of[anatomy] if config.protocols[n].asl == side]
        for side in ("control", "label")
    }
    if not any(sides.values()):
        return None
    if any(len(v) != 1 for v in sides.values()):
        raise ValueError(
            f"scanner_twin.protocol_of.{anatomy}: a session needs one control and one label "
            f"protocol, got {sides}"
        )
    return sides["control"][0], sides["label"][0]


def check_tissue(config: Any) -> None:
    """Refuse a tissue option nothing would read, and a pair that does not differ in the label only."""
    used = [name for names in config.protocol_of.values() for name in names]
    rows = [config.protocols[n] for n in used]
    weighted = any(p.b_value > 0 or p.file is not None for p in rows)
    for knob, on in (
        ("ivim", config.ivim is not None),
        ("diffusion_tensor", config.diffusion_tensor),
        ("fibres", config.fibres is not None),
    ):
        if on and not weighted:
            raise ValueError(
                f"scanner_twin.{knob} is read by a diffusion-weighted protocol: none is"
            )
    if config.knee_adc and not any(p.startswith("knee/") and p != "knee/scan" for p in config.patients):
        raise ValueError("scanner_twin.knee_adc is read by a simulated knee: patients has none")
    directed = config.diffusion_tensor or config.fibres is not None
    if not directed and any(p.b_axis == "trace" for p in rows):
        raise ValueError(
            "scanner_twin.protocols.*.b_axis: trace is read with diffusion_tensor or fibres"
        )
    if config.item == "scan":
        return
    for anatomy in config.protocol_of:
        if (pair := asl_pairs(config, anatomy)) is None:
            continue
        control, label = (config.protocols[n].model_dump(exclude={"asl"}) for n in pair)
        if control != label:
            raise ValueError(
                f"scanner_twin.protocols: {pair[0]} and {pair[1]} must differ in asl only"
            )


def resolve_dephasing(config: Any) -> None:
    """Sets an unset ``r2_prime`` to ``published`` where that is the default, so that digests and records
    name it: brains alone, a gradient echo among their protocols, and nothing that refuses the name."""
    # A series has a default of its own.
    read = config.item != "series" and config.item in ITEM_OPTIONS["r2_prime_named"].kinds
    if config.r2_prime is not None or not read:
        return
    if any(p.split("/")[0] != "brain" for p in config.patients):
        return
    echoes = any(config.protocols[n].gradient_echo for n in config.protocol_of["brain"])
    if echoes and _refusal(config, "published") is None:
        object.__setattr__(config, "r2_prime", "published")


def dephasing_source(config: Any) -> str | None:
    """``published`` or ``assumed`` where ``r2_prime`` names the rates of every tissue of the patients of
    ``config``; None where it is off, a table, or that of a series, which takes the name itself."""
    named = isinstance(config.r2_prime, str) and config.r2_prime != "off"
    return config.r2_prime if named and config.item != "series" else None


def _refusal(config: Any, source: str) -> str | None:
    """Why ``config`` cannot take the rates named ``source``, to follow the name; None if it can."""
    if config.scan_sum != "auto":
        return f" changes the signal along a readout, scan_sum: {config.scan_sum} takes one"
    if config.scan is not None and config.scan.object != "labels":
        return f" is that of named tissues: scan.object: {config.scan.object} has none, labels has"
    fields = drawn_fields(config)
    brain = any(p.split("/")[0] == "brain" for p in config.patients)
    if source == "published" and brain and not MEASURED_T[0] <= fields[0] <= fields[-1] <= MEASURED_T[1]:
        return (
            f": T2* of the brain was measured from {MEASURED_T[0]} to {MEASURED_T[1]} T, a "
            f"scanner is at {fields[0]} to {fields[-1]} T; assumed is linear in the field"
        )
    return None


def check_r2_prime(config: Any) -> None:
    """A table is that of the simulated brain's tissues, in a scan that is played; a name holds for the
    tissues of every patient, in every scan."""
    source = dephasing_source(config)
    if source is not None and (why := _refusal(config, source)):
        raise ValueError(f"scanner_twin.r2_prime: {source}{why}")
    if not isinstance(config.r2_prime, dict):
        return
    where = "scanner_twin.r2_prime"
    if other := [
        p for p in config.patients if p.split("/")[0] != "brain" or p.split("/")[1] in GIVEN
    ]:
        raise ValueError(f"{where} is that of the tissues of a simulated brain, not of {other}")
    if all(row.closed_form for row in config.protocols.values()):
        raise ValueError(f"{where} is read by a gradient echo or echo train: no protocol is one")
    known = extension_submodule(where, "functional_tissue", ("R2_PRIME_3T",)).R2_PRIME_3T
    if unknown := sorted(set(config.r2_prime) - set(known)):
        raise ValueError(f"{where}: unknown tissues {unknown}; known: {sorted(known)}")
    if negative := [k for k, v in config.r2_prime.items() if not 0 <= v < math.inf]:
        raise ValueError(f"{where} of {negative} must be finite and at least 0")


def check_target_protocol(config: Any) -> None:
    """Refuse a target no session scans, one that leaves no input, and one of a labelling pair,
    whose target is a difference."""
    if (target := config.target_protocol) is None:
        return
    where = f"scanner_twin.target_protocol {target!r}"
    for anatomy, names in config.protocol_of.items():
        if target not in names:
            raise ValueError(f"{where} is not in protocol_of.{anatomy} {names}")
        if asl_pairs(config, anatomy) is not None:
            raise ValueError(f"{where}: a labelling pair is served as a session without it")
