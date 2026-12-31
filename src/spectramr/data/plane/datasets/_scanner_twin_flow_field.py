"""The flow of ``data.scanner_twin.phase_contrast.flow_field``: read from the user's file and placed in a
patient by ``spectramr_io.flow_import``."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from spectramr.core.dispatch_snapshot import sha256_file
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.readers import Selector, read
from spectramr.data.readers.containers import has_member

__all__ = ["VESSEL", "acquire_field", "field_entry", "field_record", "in_slice", "placed", "stream"]

_KNOB = "phase_contrast.flow_field"
#: The name under which the blood of the file is served.
VESSEL = "flow_field"


def _library() -> Any:
    return part(_KNOB, "flow_import", ("FlowField", "acquire_imported", "place_flow"))


@lru_cache(maxsize=2)
def _given(row: Any) -> Any:
    """The library's ``FlowField`` of the file of ``row``; one read in a process."""
    path = Path(row.file)
    if not path.is_file():
        raise FileNotFoundError(f"scanner_twin.{_KNOB}.file: there is no file {path}")
    needed = ("velocity_cm_s", "spacing_mm", "first_mm")
    if missing := [n for n in needed if not has_member(path, n)]:
        raise ValueError(f"scanner_twin.{_KNOB}.file: {path} has no {', '.join(missing)}")
    names = (*needed, *(["lumen"] if has_member(path, "lumen") else []))
    arrays = {n: read(path, Selector(key=n)).array for n in names}
    if "lumen" in arrays:
        arrays["lumen"] = arrays["lumen"] != 0
    arrays |= {n: tuple(arrays[n].flatten().tolist()) for n in ("spacing_mm", "first_mm")}
    try:
        return _library().FlowField(**arrays, rotation=row.rotation, shift_mm=row.shift_mm)
    except ValueError as exc:
        raise ValueError(f"scanner_twin.{_KNOB}.file: {path}: {exc}") from exc


def placed(row: Any, layers: Sequence[Any]) -> tuple[list[Any], Any]:
    """``layers`` with the lumen of the file as blood, and the library's ``ImportedFlow`` in them."""
    given = _given(row.flow_field)
    if row.heart_phases == 1 and len(given.velocity_cm_s) > 1:
        raise ValueError(
            f"scanner_twin.{_KNOB}: the flow of the file changes over the beat: needs heart_phases above 1"
        )
    beat = part(_KNOB, "patient_motion", ("Heartbeat",)).Heartbeat(rr_ms=row.flow_field.rr_ms)
    try:
        painted, flow = _library().place_flow(
            list(layers), given, frames=row.heart_phases, heartbeat=beat
        )
    except ValueError as exc:
        raise ValueError(f"scanner_twin.{_KNOB}: {exc}") from exc
    return list(painted), flow


def stream(flow: Any, row: Any) -> Any:
    """The library's ``VolumeFlow`` at the first heart phase, its blood named :data:`VESSEL`."""
    first = flow.at(0, inflow=row.inflow)
    return replace(first, record={**first.record, "vessels": {VESSEL: []}})


def in_slice(row: Any, maps: Any) -> tuple[Any, Any, torch.Tensor]:
    """One slice with the blood of the file, its ``VelocityField``, and its cells ``[y, x]``."""
    [painted], flow = placed(row, [maps])
    lumen = torch.zeros(maps.pd.numel(), dtype=torch.bool, device=maps.pd.device)
    lumen[flow.cells] = True
    return painted, flow.slice(painted, 0, inflow=row.inflow), lumen.view(maps.pd.shape)


def acquire_field(row: Any, layers: list[Any], by: Any, flow: Any, scan: dict[str, Any]) -> Any:
    """The library's scan of a slab in every heart phase, with what ``acquire_volume_phase_contrast`` takes."""
    return _library().acquire_imported(layers, by, flow, noise_seed=None, inflow=row.inflow, **scan)


def field_record(config: Any) -> dict[str, Any]:
    """``{"flow_field": the file and how well its flow keeps its volume}``; empty without the option."""
    row = config.phase_contrast
    if row is None or row.flow_field is None:
        return {}
    given, own = _given(row.flow_field), row.flow_field
    kept = part(_KNOB, "flow_import", ("divergence",)).divergence(
        given.velocity_cm_s, given.spacing_mm, given.lumen
    )
    return {
        "flow_field": {
            "file": own.file, "sha256": sha256_file(own.file), "shape": list(given.velocity_cm_s.shape),
            "spacing_mm": list(given.spacing_mm), "first_mm": list(given.first_mm), "divergence": kept,
            "peak_cm_s": float(given.velocity_cm_s.square().sum(1).max().sqrt()),
        }
    }  # fmt: skip


def field_entry(flow: Any) -> dict[str, str]:
    """What the library tells of the flow in this patient, as the metadata of an item: JSON, so that a batch
    carries one key."""
    keys = ("beat_ms", "divergence", "steady_share")
    return {"flow_field": json.dumps({k: flow.record[k] for k in keys}, sort_keys=True)}
