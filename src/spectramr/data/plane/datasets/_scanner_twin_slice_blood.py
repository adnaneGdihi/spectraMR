"""The blood in the maps of a slice: dark after a spin echo, or flowing. All data is SIMULATED."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from spectramr.config.schemas.data.scanner_twin_anatomy import ANATOMIES
from spectramr.data.plane.datasets._scanner_twin_heart import moves
from spectramr.data.plane.datasets._scanner_twin_library import part

__all__ = ["dark_blood", "flow_of", "has_blood", "record_of", "with_blood_flow", "with_flow"]


#: Of the families that refocus with pulses, how long blood must stay in the slice to give an echo: from
#: the excitation to the last refocusing pulse before the centre of k-space.
_REFOCUSED = {
    **dict.fromkeys(
        ("spin_echo", "inversion_recovery", "spin_echo_planar", "diffusion_echo_planar"),
        lambda p: p.te_ms / 2,
    ),
    "steam": lambda p: p.te_ms / 2 + p.sequence["tm_ms"],
    "fast_spin_echo": lambda p: p.te_ms - p.echo_spacing_ms / 2,
}


def dark_blood(config: Any, protocol: Any, maps: Any) -> Any:
    """``maps`` with the blood that ``protocol`` still sees; the same maps for a gradient echo, a file
    and an anatomy without blood."""
    span = None if protocol.file is not None else _REFOCUSED.get(protocol.family)
    followed = config.spin_physics is not None and config.spin_physics.blood_history is not None
    if not config.blood_outflow or followed or span is None or not has_blood(maps):
        return maps
    library = part("blood_outflow", "patient_motion", ("blood_outflow",))
    flow = config.blood_flow and flow_of(config.blood_flow).velocity()
    return library.blood_outflow(maps, span(protocol), velocity_cm_s=flow)


def flow_of(row: Any, **given: Any) -> Any:
    library = part("blood_flow", "blood_flow", ("BloodFlow",))
    return library.BloodFlow(**row.model_dump(exclude={"vessels", "phase"}), **given)


def with_flow(maps: Any, flow: Any) -> Any:
    """``maps`` whose blood flows as ``flow``; a slab is scanned layer by layer."""
    if hasattr(maps, "layers"):
        return replace(maps, layers=tuple(replace(m, flow=flow) for m in maps.layers))
    return replace(maps, flow=flow)


#: ``blood_flow.phase`` as the library takes it.
_SYSTOLE = {"systole": True, "diastole": False, "mean": None}


def with_blood_flow(config: Any, maps: Any) -> Any:
    """``maps`` with the configured flow at the part of the beat that ``blood_flow.phase`` names; unset:
    diastole for a heart that beats, as the target shows it, else the mean over the beat."""
    # The blood of a slab is an argument of its scan, not a part of its maps.
    if config.blood_flow is None or config.volume is not None or not has_blood(maps):
        return maps
    phase = config.blood_flow.phase
    if phase is None:
        phase = "diastole" if moves(config, record_of(maps)["anatomy"])[1] else "mean"
    return with_flow(maps, flow_of(config.blood_flow, systole=_SYSTOLE[phase]))


def has_blood(maps: Any) -> bool:
    """Read from the row of the anatomy, so no scan waits for the device. The volumes of measured
    brains name no anatomy, and no brain here has blood."""
    anatomy = record_of(maps).get("anatomy")
    return anatomy is not None and ANATOMIES[anatomy].blood


def record_of(maps: Any) -> dict[str, Any]:
    """A slab of water and fat keeps the record of the patient in its layers."""
    return maps.layers[0].record if hasattr(maps, "layers") else maps.record
