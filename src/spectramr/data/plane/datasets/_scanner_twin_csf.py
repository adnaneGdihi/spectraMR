"""The cerebrospinal fluid of ``data.scanner_twin.phase_contrast.csf``: how ``spectramr_io`` moves it in one
slice or a slab. All data is SIMULATED."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_csf import csf_heights
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.plane.datasets._scanner_twin_ranges import between
from spectramr.data.plane.datasets._twin_generators import derived_seed

__all__ = ["csf_entry", "csf_field", "csf_flow", "csf_mask", "csf_part", "csf_record", "with_csf"]

_KNOB = "phase_contrast.csf"


def _drawn(csf: Any, patient_seed: int) -> dict[str, Any]:
    """The library's ``CsfPulse`` and ``CsfBreath`` of a patient, and the diameter of the aqueduct."""
    gen = generator_from_seed(derived_seed(patient_seed, "phase_contrast.csf"))
    rows = {n: getattr(csf, n) for n in ("aqueduct_ul", "subarachnoid_ul", "net_ml_min")}
    # Each takes its draw, so that stating one leaves the others.
    pulse = {n: between((0, 0) if v is None else v, gen) for n, v in rows.items()}
    pulse = {n: v for n, v in pulse.items() if rows[n] is not None}
    pulse |= {n: v for n in ("aqueduct_lag_deg", "lags_deg") if (v := getattr(csf, n)) is not None}
    diameter, phase = between(csf.aqueduct_mm or (0, 0), gen), None
    out = {"pulse": part(_KNOB, "csf_flow", ("CsfPulse",)).CsfPulse(**pulse), "breath": None}
    if csf.breath is not None:
        phase = between(csf.breath.phase, gen)
        own = csf.breath.model_dump(include={"ventricles", "neck"}, exclude_none=True)
        out["breath"] = part(_KNOB, "csf_slab", ("CsfBreath",)).CsfBreath(phase, **own)
    return out | {"aqueduct_mm": diameter if csf.aqueduct_mm else None}


def csf_record(config: Any, patient_seed: int) -> dict[str, Any]:
    """``{"csf": what moves in this patient}``; empty without the option."""
    if config.phase_contrast is None or (csf := config.phase_contrast.csf) is None:
        return {}
    drawn = _drawn(csf, patient_seed)
    pulse, breath = drawn["pulse"], drawn["breath"]
    names = ("aqueduct_ul", "subarachnoid_ul", "net_ml_min", "aqueduct_lag_deg", "lags_deg")
    out = {n: getattr(pulse, n) for n in names} | {"aqueduct_mm": drawn["aqueduct_mm"]}
    return {"csf": out | {"breath": breath and breath.record()}}


def csf_entry(config: Any, patient_seed: int) -> dict[str, str]:
    """:func:`csf_record` as the metadata of an item: JSON, so that a batch carries one key."""
    return {k: json.dumps(v, sort_keys=True) for k, v in csf_record(config, patient_seed).items()}


def with_csf(csf: Any, layers: list[Any], patient_seed: int) -> list[Any]:
    """``layers`` with the aqueduct and the fourth ventricle in those that cut them."""
    if not (csf.aqueduct_mm or csf.fourth_ventricle):
        return layers
    flow = part(f"{_KNOB}.aqueduct_mm", "csf_flow", ("add_aqueduct",))
    slab = part(f"{_KNOB}.fourth_ventricle", "csf_slab", ("add_fourth_ventricle",))
    ranges, diameter = csf_heights(), _drawn(csf, patient_seed)["aqueduct_mm"]
    out = []
    for maps in layers:
        z = maps.record.get("volume", {}).get("z_mm", maps.record.get("slice_z_mm", 0.0))
        cut = {name for name, (low, high) in ranges.items() if low < z < high}
        if csf.fourth_ventricle and "fourth_ventricle" in cut:
            maps = slab.add_fourth_ventricle(maps)
        if csf.aqueduct_mm and "aqueduct_mm" in cut:
            maps = flow.add_aqueduct(maps, diameter_mm=diameter)
        out.append(maps)
    return out


def _moves(row: Any, patient_seed: int) -> dict[str, Any]:
    """What both of the library's functions take. ``rr_ms`` reaches them with the beat."""
    beat = part(_KNOB, "patient_motion", ("Heartbeat",)).Heartbeat(rr_ms=row.csf.rr_ms)
    drawn = _drawn(row.csf, patient_seed)
    return {
        "pulse": drawn["pulse"], "breath": drawn["breath"], "frames": row.heart_phases,
        "heartbeat": beat, "profile": row.profile,
    }  # fmt: skip


def csf_field(row: Any, maps: Any, patient_seed: int, blood: Any = None) -> Any:
    """The library's ``VelocityField`` of the CSF of a slice, joined to that of its ``blood``."""
    library, how = part(_KNOB, "csf_flow", ("csf_velocity",)), _moves(row, patient_seed)
    if blood is not None:  # the speed of blood depends on the share of the beat alone
        blood = replace(blood, heartbeat=how["heartbeat"])
    return library.csf_velocity(maps, **how, blood=blood)


def csf_part(row: Any) -> str:
    """The CSF whose volume flow is served."""
    return "aqueduct" if row.csf.aqueduct_mm else "subarachnoid"


def csf_mask(maps: Any, name: str) -> torch.Tensor:
    """The cells of the CSF ``name`` of a slice, bool ``[y, x]``."""
    library = part(_KNOB, "csf_flow", ("CsfPulse", "csf_waves"))
    _, parts = library.csf_waves(
        maps, library.CsfPulse(), frames=2, rr_ms=1000.0, heartbeat=None, profile="plug", breath=None
    )  # fmt: skip
    return {part_name: cells for part_name, cells, *_ in parts}[name]


def csf_flow(row: Any, layers: list[Any], patient_seed: int) -> Any:
    """The library's ``VolumeFlow`` of the CSF of a slab, whose waveforms, one per layer, are grouped by the
    part of the CSF that they move."""
    library = part(_KNOB, "csf_slab", ("csf_slab",))
    flow = library.csf_slab(layers, **_moves(row, patient_seed))
    owner = [note["part"] for note in flow.record["csf"]]
    names = list(dict.fromkeys(owner))
    record = {**flow.record, "vessels": {name: [] for name in names}}
    return replace(flow, group=[names.index(name) for name in owner], record=record)
