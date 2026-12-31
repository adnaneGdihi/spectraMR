"""Which files and acquisition values make one person's measured session.

A session comes from a v1 manifest (subject and contrast of each repetition) or from a session file:

.. code-block:: yaml

    session_version: '1'
    subject_id: 2022061203
    contrasts:
      T1: {files: [T101.h5, T102.h5]}          # repetitions; the first is the input
      FLAIR: {files: [f01.h5], ti_ms: 1655}    # a value the header lacks
    slices: [8, 9]                             # optional; every slice otherwise
    coil_maps: estimate                        # optional; the arm's policy otherwise

An acquisition value is the file header's; else the session file's; else the arm's declaration.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple

import yaml

from spectramr.config.schemas.data.real_sessions import SESSION_VALUES
from spectramr.data.index.m4raw_identity import order_repetitions
from spectramr.data.index.manifest_v1 import read_v1
from spectramr.data.io_strategies import _h5_header_and_attrs
from spectramr.data.ismrmrd_header import read_ismrmrd_header

logger = logging.getLogger(__name__)

__all__ = ["Session", "protocol_values", "session_from_file", "sessions_from_manifest"]

_VERSION = "1"
_KEYS = {"session_version", "subject_id", "contrasts", "slices", "coil_maps"}
#: Session value -> parsed ISMRMRD header field.
_HEADER = {
    "tr_ms": "TR", "te_ms": "TE", "ti_ms": "TI",
    "field_t": "system_field_strength_T", "echo_train": "echo_train_length",
    "slice_mm": "slice_thickness_mm",
}  # fmt: skip
#: Read from the header alone: the in-plane field of view in mm.
FOV_KEY = "fov_mm"
#: The header's ``flipAngle_deg``: the refocusing angle of these spin echoes, or 0; never read as
#: ``flip_deg``, which is the excitation angle, as in the simulator.
HEADER_FLIP = "header_flip_deg"


class Session(NamedTuple):
    subject: str
    #: Contrast name to its repetitions, the input one first.
    files: dict[str, list[Path]]
    #: Contrast name to the values the session file states.
    stated: dict[str, dict[str, float]]
    #: None: every slice.
    slices: list[int] | None = None
    #: None: the arm's ``coil_maps_missing``.
    coil_maps: str | None = None


def sessions_from_manifest(manifest: str, contrasts: Sequence[str]) -> list[Session]:
    """One session per subject of the manifest; a subject lacking a contrast raises by name, and so
    does a manifest whose split hints differ: all its records would be read as one split."""
    found: dict[str, dict[str, list[Path]]] = {}
    records = read_v1(manifest, knob="data.mixed.real_sessions.manifest").records
    if len(hints := {r.get("split_hint") for r in records}) > 1:
        raise ValueError(
            f"{manifest}: records of several splits {sorted(map(str, hints))}; data.mixed."
            "real_sessions reads a whole manifest, so declare one manifest per split"
        )
    for record in records:
        name = str(record.get("contrast"))
        if name not in contrasts:
            continue
        if not (subject := record.get("subject_id")):
            raise ValueError(f"{manifest}: {record['primary_path']} has no subject_id")
        found.setdefault(str(subject), {}).setdefault(name, []).append(Path(record["primary_path"]))
    if not found:
        raise ValueError(f"{manifest}: no record of contrasts {list(contrasts)}")
    lacking = {
        s: sorted(set(contrasts) - set(f)) for s, f in found.items() if len(f) < len(contrasts)
    }
    if lacking:
        raise ValueError(
            f"{manifest}: subjects lack contrasts, e.g. {dict(list(lacking.items())[:3])}"
        )
    return [
        Session(subject, {c: order_repetitions(files[c]) for c in contrasts}, {})
        for subject, files in sorted(found.items())
    ]


def session_from_file(path: str | Path, contrasts: Sequence[str]) -> Session:
    """The session of one session file; what it lacks or does not know raises by name."""
    path = Path(path)
    doc = yaml.safe_load(path.read_text())
    if not isinstance(doc, Mapping) or str(doc.get("session_version")) != _VERSION:
        raise ValueError(f"{path}: not a session file of session_version '{_VERSION}'")
    if unknown := sorted(set(doc) - _KEYS):
        raise ValueError(f"{path}: unknown keys {unknown}")
    if not doc.get("subject_id"):
        raise ValueError(f"{path}: subject_id is missing")
    stated_contrasts = doc.get("contrasts") or {}
    if set(stated_contrasts) != set(contrasts):
        raise ValueError(
            f"{path}: contrasts {sorted(stated_contrasts)}; the arm reads {list(contrasts)}"
        )
    if (maps := doc.get("coil_maps")) not in (None, "raise", "estimate"):
        raise ValueError(f"{path}: coil_maps {maps!r} is not 'raise' or 'estimate'")
    files, stated = {}, {}
    for name in contrasts:
        entry = dict(stated_contrasts[name])
        listed = [path.parent / f for f in entry.pop("files", ())]
        if not listed or (absent := [str(f) for f in listed if not f.is_file()]):
            raise FileNotFoundError(f"{path}: contrast {name}: no file {absent if listed else ''}")
        if unknown := sorted(set(entry) - set(SESSION_VALUES)):
            raise ValueError(f"{path}: contrast {name}: unknown keys {unknown}")
        files[name], stated[name] = listed, {k: float(v) for k, v in entry.items()}
    return Session(str(doc["subject_id"]), files, stated, doc.get("slices"), maps)


@lru_cache(maxsize=4096)
def _header_values(path: Path) -> dict[str, Any]:
    raw, _ = _h5_header_and_attrs(path)
    parsed = read_ismrmrd_header(raw) if raw is not None else {}
    values: dict[str, Any] = {}
    for key, name in _HEADER.items():
        value = parsed.get(name)
        value = value[0] if isinstance(value, list | tuple) and value else value
        if value is not None and value != []:
            values[key] = float(value)
    if (flip := parsed.get("flip_angle_deg")) is not None and flip != []:
        values[HEADER_FLIP] = float(flip[0] if isinstance(flip, list | tuple) else flip)
    if fov := parsed.get("encoded_fov_mm"):
        values[FOV_KEY] = (float(fov[0]), float(fov[1]))
    return values


def protocol_values(
    path: Path, contrast: Any, stated: Mapping[str, float]
) -> tuple[dict[str, Any], dict[str, str]]:
    """``(values, source of each)`` of a contrast read from ``path``. A value nobody gives, and a
    session file that contradicts the header, raise by name."""
    header = _header_values(path)
    values: dict[str, Any] = {}
    sources: dict[str, str] = {}
    for key in SESSION_VALUES:
        declared = getattr(contrast, key)
        if key in header:
            if key in stated and abs(stated[key] - header[key]) > 1e-6:
                raise ValueError(
                    f"{path.name}: the header says {key}={header[key]}, the session file {stated[key]}"
                )
            values[key], sources[key] = header[key], "header"
        elif key in stated:
            values[key], sources[key] = stated[key], "session file"
        elif declared is not None:
            values[key], sources[key] = float(declared), "declared"
        else:
            raise ValueError(
                f"{path.name}: {key} of contrast {contrast.contrast} is in neither the header, the "
                "session file nor data.mixed.real_sessions.contrasts"
            )
    if FOV_KEY not in header:
        raise ValueError(f"{path.name}: the header lacks encodedSpace fieldOfView_mm")
    values[FOV_KEY] = header[FOV_KEY]
    if HEADER_FLIP in header:
        values[HEADER_FLIP], sources[HEADER_FLIP] = header[HEADER_FLIP], "header"
    return values, sources
