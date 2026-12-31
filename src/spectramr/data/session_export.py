"""A session item, simulated or measured, as a session file (:mod:`spectramr.data.session_file`)."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from spectramr.core.scan_faults import FAULT_NAMES
from spectramr.data.plane.datasets._scanner_twin_contrast_sets import input_contrasts
from spectramr.data.plane.datasets._scanner_twin_ids import patient_of
from spectramr.data.session_faults import Faults
from spectramr.data.session_file import (
    ACQUISITION_NAMES,
    ACQUISITION_VALUES,
    OBJECT_MAPS,
    SCANNER_ERRORS,
    ContrastScan,
    SessionRecord,
    write_session_file,
)
from spectramr.data.session_slots import vector_values

__all__ = ["export_dataset", "session_record"]


def _known(item: Mapping[str, Any], key: str) -> bool:
    return key in item and bool(item.get(f"has_{key}", True))


def session_record(
    items: Sequence[Mapping[str, Any]],
    names: Sequence[str],
    *,
    anatomy: str | None = None,
    phase_encode_axis: int | None = None,
) -> SessionRecord:
    """``items``: the slices of one session, as the dataset returns them; ``names``: the contrasts of
    their rows. The items' scale is taken back out, so the file holds the k-space's own units,
    and what the items say of their faults (``scan_record``). ``phase_encode_axis`` is stated where it is
    given. A noise that was estimated is left out, not stated."""
    first = items[0]
    faults = None
    if "fault_strength" in first:
        faults = Faults(FAULT_NAMES, first["fault_strength"], first["fault_known"].bool())
    if len({i["subject_id"] for i in items}) > 1:
        raise ValueError("the slices of one session belong to one subject")
    if "target_acquisition_params" in first:
        raise ValueError(
            "data.scanner_twin.target_protocol: the target's scan has no place in a session file"
        )
    if len(names) != len(first["acquisition_params"]):
        raise ValueError(f"{list(names)} name {len(first['acquisition_params'])} contrasts")

    def stacked(key: str, at: int | None = None, scaled: bool = False) -> torch.Tensor:
        parts = [
            (i[key] if at is None else i[key][at]) * (i["scale"] if scaled else 1) for i in items
        ]
        return torch.stack(parts)

    measured = "free_contrast_gain" in first
    sources = json.loads(first["value_sources"]) if measured else {}
    contrasts = {}
    for at, name in enumerate(names):
        row = first["acquisition_params"][at]
        stated: dict[str, Any] = {"family": "spin_echo", "TI_ms": 0.0}
        if not all(bool(i.get("contrast_present", torch.ones(at + 1))[at]) for i in items):
            contrasts[name] = ContrastScan({**stated, **_stated(row)})
            continue
        stated |= {**vector_values(first["acquisition_vector"][at]), **_stated(row)}
        if phase_encode_axis is not None:
            stated["phase_encode_axis"] = phase_encode_axis
        if not measured or sources.get(name, {}).get("noise_sd") == "session file":
            noise = [float(i["acquisition_vector"][at, 10] * i["scale"]) for i in items]
            stated["noise_sd"] = noise if len(noise) > 1 else noise[0]
        contrasts[name] = ContrastScan(
            stated,
            kspace=stacked("contrast_kspace", at, scaled=True),
            mask=stacked("contrast_mask", at),
            reference=(
                stacked("reference_contrasts", at, scaled=True)
                if _known(first, "reference_contrasts")
                else None
            ),
        )
    maps = {k: k for k in OBJECT_MAPS} | {e: f"error_{e}" for e in SCANNER_ERRORS}
    maps["motion_path"] = "motion_path"
    held = {
        name: stacked(key, scaled=name in ("pd", "perfusion"))
        for name, key in maps.items()
        if _known(first, key)
    }
    held = {k: v.squeeze(1) if v.ndim == 4 and k != "motion_path" else v for k, v in held.items()}
    return SessionRecord(
        subject_id=str(first["subject_id"]),
        origin="measured" if measured else "simulated",
        contrasts=contrasts,
        coil_maps=stacked("sensitivity_complex"),
        normalise_maps=False,
        anatomy=anatomy,
        object_maps={k: v for k, v in held.items() if k in OBJECT_MAPS},
        scanner_errors={k: v for k, v in held.items() if k in SCANNER_ERRORS},
        faults=faults,
    )


def _stated(row: Mapping[str, Any]) -> dict[str, Any]:
    known = {*ACQUISITION_VALUES, *ACQUISITION_NAMES}
    if unknown := sorted(set(row) - known):
        raise ValueError(f"a session file has no place for the acquisition values {unknown}")
    return dict(row)


def _sessions(dataset: Any, limit: int | None) -> Iterator[list[dict[str, Any]]]:
    """The items of ``dataset`` by session: consecutive slices of one measured person, or one
    simulated item."""
    held: list[dict[str, Any]] = []
    done = 0
    for index in range(len(dataset)):
        item = dataset[index]
        same = held and "free_contrast_gain" in item and held[0]["subject_id"] == item["subject_id"]
        if held and not same:
            yield held
            held, done = [], done + 1
            if done == limit:
                return
        held.append(item)
    if held:
        yield held


def export_dataset(
    dataset: Any, twin: Any, folder: str | Path, limit: int | None = None
) -> list[Path]:
    """One file per session of ``dataset`` (the first ``limit``). ``twin``: ``data.scanner_twin``."""
    paths = []
    simulated = getattr(dataset, "scanner", None) is not None
    axis = twin.phase_encode_axis if simulated else getattr(dataset, "phase_encode_axis", None)
    for items in _sessions(dataset, limit):
        anatomy = _anatomy(dataset, twin, str(items[0]["subject_id"]))
        record = session_record(
            items, input_contrasts(twin, anatomy), anatomy=anatomy,
            phase_encode_axis=axis,
        )  # fmt: skip
        stem = items[0]["file_id"] if len(items) == 1 else items[0]["subject_id"]
        paths.append(write_session_file(Path(folder) / f"{stem}.h5", record))
    return paths


def _anatomy(dataset: Any, twin: Any, subject: str) -> str:
    if (scanner := getattr(dataset, "scanner", None)) is not None:
        return str(scanner.classes[patient_of(subject)[1]][0])
    (only,) = twin.protocol_of
    return str(only)
