"""Which contrast of a session file is which input of an arm trained on sessions, and the settings
of each: the file's, else the arm's declaration; a value neither gives raises by name."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import torch

from spectramr.data.plane.datasets._scanner_twin_contrast_sets import input_contrasts
from spectramr.data.session_file import SessionFile

__all__ = [
    "FileSettings",
    "SessionSlots",
    "Slot",
    "acquisition_row",
    "session_slots",
    "settled",
    "vector_row",
    "vector_values",
]

#: File value to the field of ``RealContrastSchema`` that declares it for an arm.
_DECLARED = {
    "TR_ms": "tr_ms", "TE_ms": "te_ms", "TI_ms": "ti_ms", "FA_deg": "flip_deg",
    "field_t": "field_t", "echo_train": "echo_train",
}  # fmt: skip
#: What a signal formula reads, beside the TI of an inversion recovery.
_SETTINGS = ("family", "TR_ms", "TE_ms", "FA_deg", "b_s_per_mm2")
#: What ``acquisition_vector`` holds beside TI (0: no inversion) and the noise.
_NEEDED = (*_SETTINGS, "voxel_mm", "field_t", "echo_train")
#: Columns a row of the acquisition table has only where the file states them.
_OPTIONAL = ("averages", "minutes", "contrast_dose_mmol_kg", "asl")


class Slot(NamedTuple):
    """One input of the arm."""

    protocol: str
    #: Names a file may give it, the protocol first.
    names: tuple[str, ...]
    #: Values the arm declares for measured scans of it, by file name.
    declared: Mapping[str, Any]
    #: The simulator's protocol, for the settings of a contrast nobody scanned.
    simulated: Any


class SessionSlots(NamedTuple):
    #: Anatomy to its inputs, in the network's order.
    of: dict[str, tuple[Slot, ...]]

    def match(self, file: SessionFile) -> tuple[tuple[Slot, str | None], ...]:
        """Each input with the file's contrast of it, None where the file has none."""
        fits = {a: _matched(slots, file) for a, slots in self.of.items()}
        if file.anatomy is not None:
            if file.anatomy not in fits:
                raise ValueError(f"{file.path}: anatomy {file.anatomy!r}; the arm has {list(fits)}")
            fits = {file.anatomy: fits[file.anatomy]}
        good = {a: m for a, (m, unknown) in fits.items() if not unknown}
        if not good:
            known = {a: [s.names for s in slots] for a, slots in self.of.items()}
            raise ValueError(
                f"{file.path}: contrasts {file.names} are not all inputs of the arm, which are "
                f"{known}; state 'protocol' on a contrast that has another name"
            )
        if len({tuple(n for _, n in m) for m in good.values()}) > 1:
            raise ValueError(f"{file.path}: state 'anatomy': its contrasts fit {sorted(good)}")
        return next(iter(good.values()))


def _matched(slots: tuple[Slot, ...], file: SessionFile) -> tuple[tuple, list[str]]:
    taken: dict[int, str] = {}
    unknown = []
    for name in file.names:
        asked = file.stated[name].get("protocol", name)
        at = next((i for i, s in enumerate(slots) if asked in s.names), None)
        if at is None:
            unknown.append(name)
        elif at in taken:
            raise ValueError(f"{file.path}: {taken[at]!r} and {name!r} are both {asked!r}")
        else:
            taken[at] = name
    return tuple((s, taken.get(i)) for i, s in enumerate(slots)), unknown


def session_slots(data: Any) -> SessionSlots:
    """The inputs of an arm with data block ``data``; an arm that is not trained on sessions raises."""
    twin = getattr(data, "scanner_twin", None)
    if str(data.dataset_type) != "scanner_twin" or twin is None or twin.item != "session":
        raise ValueError(
            "a session file is read by an arm trained on sessions: data.dataset_type: scanner_twin "
            f"with data.scanner_twin.item: session, got {data.dataset_type!r}"
        )
    mixed = getattr(data, "mixed", None)
    side = getattr(mixed, "real_sessions", None) or getattr(mixed, "session_files", None)
    declared = {c.protocol: c for c in (side.contrasts if side else ())}

    def slot(protocol: str) -> Slot:
        row = declared.get(protocol)
        names = (protocol,) if row is None else (protocol, row.contrast)
        return Slot(protocol, names, _values_of(row), twin.protocols[protocol])

    return SessionSlots(
        {a: tuple(slot(p) for p in input_contrasts(twin, a)) for a in twin.protocol_of}
    )


def _values_of(row: Any) -> dict[str, Any]:
    if row is None:
        return {}
    found = {name: getattr(row, key) for name, key in _DECLARED.items()}
    found |= {"family": row.family, "b_s_per_mm2": 0.0}
    return {k: v for k, v in found.items() if v is not None}


def settled(file: SessionFile, slot: Slot, name: str) -> tuple[dict[str, Any], dict[str, str]]:
    """``(values, source of each)`` of a contrast the file holds."""
    stated = file.stated[name]
    values = {**slot.declared, **stated}
    if absent := [k for k in _NEEDED if k not in values]:
        raise ValueError(
            f"{file.path} contrast {name}: {absent} are neither in the file nor declared by the arm"
        )
    if values.get("family") == "inversion_recovery" and "TI_ms" not in values:
        raise ValueError(f"{file.path} contrast {name}: an inversion recovery without TI_ms")
    return values, {k: "session file" if k in stated else "declared" for k in values}


def acquisition_row(file: SessionFile, slot: Slot, name: str | None) -> dict[str, Any]:
    """The contrast's row of ``acquisition_params``. A contrast the file does not name takes the
    settings the arm declares, or those of a simulated spin echo; another sequence's are only known
    once it is played, so the file must state them."""
    if name in file.scanned:
        values = settled(file, slot, str(name))[0]
    elif name is not None or slot.declared:
        values = {**slot.declared, **file.stated.get(str(name), {})}
    elif slot.simulated.closed_form:
        row = slot.simulated
        values = {
            "TR_ms": row.tr_ms,
            "TE_ms": row.te_ms,
            "FA_deg": 90.0,
            "b_s_per_mm2": row.b_value,
        }
        values["family"] = "spin_echo"
    else:
        values = {}
    if absent := [k for k in _SETTINGS if values.get(k) is None]:
        raise ValueError(
            f"{file.path}: the settings {absent} of the contrast {slot.protocol!r}, which was not "
            "scanned, are unknown: add its group, without kspace, and state them"
        )
    out = {k: float(values[k]) for k in _SETTINGS if k != "family"}
    out |= {"TI_ms": float(values.get("TI_ms", 0.0)), "family": values["family"]}
    return out | {k: values[k] for k in _OPTIONAL if k in values}


def vector_row(values: Mapping[str, Any]) -> list[float]:
    """The twelve columns of ``acquisition_vector`` (``_scanner_twin_targets``), noise 0."""
    field_t = values["field_t"]
    return [
        values["TR_ms"] * 1e-3, values["TE_ms"] * 1e-3, values.get("TI_ms", 0.0) * 1e-3,
        math.radians(values["FA_deg"]), values["b_s_per_mm2"] * 1e-3, *values["voxel_mm"],
        field_t, math.log10(field_t), 0.0, values["echo_train"] / 100,
    ]  # fmt: skip


def vector_values(row: torch.Tensor) -> dict[str, Any]:
    """The file values of one row of ``acquisition_vector``: the inverse of :func:`vector_row`."""
    v = [float(x) for x in row]
    return {
        "TR_ms": v[0] * 1e3, "TE_ms": v[1] * 1e3, "TI_ms": v[2] * 1e3, "FA_deg": math.degrees(v[3]),
        "b_s_per_mm2": v[4] * 1e3, "voxel_mm": v[5:8], "field_t": v[8],
        "echo_train": float(round(v[11] * 100)),
    }  # fmt: skip


class FileSettings(NamedTuple):
    """What the header of one file says of its contrasts, in the order of the arm's inputs."""

    rows: list[dict[str, Any]]
    #: ``acquisition_vector`` without the noise; zeros for a contrast that was not scanned.
    vectors: torch.Tensor
    #: Stated noise, one number or one a slice; None: estimated from each slice.
    noise: list[float | tuple[float, ...] | None]
    sources: dict[str, dict[str, str]]
    has_reference: bool

    @classmethod
    def of(cls, file: SessionFile, matched: Sequence[tuple[Slot, str | None]]) -> FileSettings:
        referenced = {f"contrasts/{c}/reference" in file.shapes for c in file.scanned}
        if len(referenced) > 1:
            raise ValueError(f"{file.path}: some contrasts have a reference, others none")
        rows = [acquisition_row(file, slot, name) for slot, name in matched]
        vectors, sources = torch.zeros((len(matched), 12)), {}
        noise: list[float | tuple[float, ...] | None] = [None] * len(matched)
        for i, (slot, name) in enumerate(matched):
            if name is None or name not in file.scanned:
                continue
            values, found = settled(file, slot, name)
            vectors[i] = torch.tensor(vector_row(values), dtype=torch.float32)
            noise[i] = values.get("noise_sd")
            if noise[i] is None:
                found["noise_sd"] = "estimated"
            sources[slot.protocol] = found
        return cls(rows, vectors, noise, sources, referenced == {True})
