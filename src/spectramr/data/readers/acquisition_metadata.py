"""Header readers for :class:`LoadAcquisitionMetadata`.

One reader per ``acquisition_metadata.source`` (BIDS JSON, DICOM, HDF5
attributes, ISMRMRD header) plus the dispatch and default-coalescing step.
"""

from __future__ import annotations

import functools
import json
import logging
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, get_args

from spectramr.config.schemas.data import AcquisitionMetadataSource
from spectramr.data.readers import containers
from spectramr.infrastructure.physics.m4raw_pseudo_gt import parse_acquisition_header

logger = logging.getLogger(__name__)


class MissingAcquisitionMetadata(KeyError):  # noqa: N818
    """Raised in strict mode when a required metadata field is missing."""


_BIDS_KEYMAP: dict[str, str] = {
    # BIDS canonical → our internal name (units converted in _from_bids_json).
    "EchoTime": "TE",
    "RepetitionTime": "TR",
    "InversionTime": "TI",
    "FlipAngle": "FA",
    "MagneticFieldStrength": "B0",
    "DiffusionBValue": "b_value",
}

_DICOM_KEYMAP: dict[str, tuple[int, int]] = {
    "TE": (0x0018, 0x0081),
    "TR": (0x0018, 0x0080),
    "TI": (0x0018, 0x0082),
    "FA": (0x0018, 0x1314),
    "B0": (0x0018, 0x0087),
}


def _from_bids_json(path: Path) -> dict[str, float]:
    """Parse a BIDS sidecar and emit our internal key names.

    BIDS stores TE / TR / TI in **seconds**; we convert to milliseconds
    (matches AcquisitionParamsSchema and the rest of the codebase).
    """
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    out: dict[str, float] = {}
    for bids_key, our_key in _BIDS_KEYMAP.items():
        if bids_key not in raw:
            continue
        val = raw[bids_key]
        # Convert seconds → milliseconds for times.
        if our_key in ("TE", "TR", "TI"):
            val = float(val) * 1000.0
        out[our_key] = float(val)
    return out


def _from_dicom_path(path: Path) -> dict[str, float]:
    """Read DICOM headers and emit our internal key names.

    Reads the first DICOM in the series; assumes acquisition parameters
    are constant across the series.
    """
    from spectramr.data.readers.headers import read_dicom_elements

    names = {k: f"({g:04X},{e:04X})" for k, (g, e) in _DICOM_KEYMAP.items()}
    values = read_dicom_elements(path, list(names.values()))
    out: dict[str, float] = {}
    for our_key, name in names.items():
        try:
            out[our_key] = float(values[name])
        except (TypeError, ValueError):
            continue
    return out


def _from_h5_attrs(path: Path) -> dict[str, float]:
    """FastMRI-style root attributes (``TE``, ``TR``, ``TI``, ``FA``, ``B0``) of an HDF5 file."""
    attrs = containers.read_attrs(path)
    out: dict[str, float] = {}
    for key in ("TE", "TR", "TI", "FA", "B0"):
        if key in attrs:
            try:
                out[key] = float(attrs[key])
            except (TypeError, ValueError):
                continue
    return out


#: ``read_header_tags`` key -> internal name. TE/TR/TI are already ms.
_ISMRMRD_KEYMAP: dict[str, str] = {
    "TE": "TE",
    "TR": "TR",
    "TI": "TI",
    "flip_angle": "FA",
    "field_strength_T": "B0",
}


def read_header_tags(path: Path) -> dict[str, object]:
    """:func:`parse_acquisition_header` of the file's ``ismrmrd_header``; ``{}`` without one."""
    if not path.exists():
        raise FileNotFoundError(f"H5 file not found: {path}")
    try:
        raw = containers.read_string(path, "ismrmrd_header")
    except KeyError:  # no such dataset: both backends raise it
        return {}
    xml = raw.decode() if isinstance(raw, bytes | bytearray) else str(raw)
    return parse_acquisition_header(xml)


@functools.lru_cache(maxsize=4096)
def _from_ismrmrd_header(path_str: str) -> tuple[tuple[str, float], ...]:
    """Header values of one file, cached so each sample does not reopen the h5."""
    parsed = read_header_tags(Path(path_str))
    return tuple(
        (ours, float(parsed[theirs]))  # type: ignore[arg-type]
        for theirs, ours in _ISMRMRD_KEYMAP.items()
        if isinstance(parsed.get(theirs), float)
    )


def _from_bids_sidecar(image_path: Path) -> dict[str, Any]:
    """The sibling ``.json`` of an image, ``.nii``/``.nii.gz``/``.h5``/``.npy`` stripped first."""
    stem = image_path.name
    for suffix in (".nii.gz", ".nii", ".h5", ".npy"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    sidecar = image_path.with_name(f"{stem}.json")
    if not sidecar.exists():
        return {}
    return _from_bids_json(sidecar)


#: The file reader per ``acquisition_metadata.source``; ``yaml_inline`` reads no file.
_FILE_READERS: dict[str, Callable[[Path], dict[str, Any]]] = {
    "bids_json": _from_bids_sidecar,
    "dicom": _from_dicom_path,
    "h5_attrs": _from_h5_attrs,
    "ismrmrd_header": lambda path: dict(_from_ismrmrd_header(str(path))),
}


def _read_metadata(
    source: AcquisitionMetadataSource,
    image_path: Path | None,
    defaults: dict[str, Any],
) -> dict[str, Any]:
    """Dispatch to the right reader for the configured source."""
    if source not in get_args(AcquisitionMetadataSource):
        raise ValueError(f"Unknown acquisition metadata source: {source}")
    if source == "yaml_inline":
        return dict(defaults)
    if image_path is None:
        raise MissingAcquisitionMetadata(
            f"acquisition_metadata.source={source!r} reads a file, but this subject carries no "
            "path (neither source_path nor an image path); the defaults would stand in for it."
        )
    if source not in _FILE_READERS:
        raise ValueError(f"Unknown acquisition metadata source: {source}")
    return _FILE_READERS[source](image_path)


def _coalesce(
    parsed: dict[str, Any],
    defaults: dict[str, Any],
    fields: list[str],
    strict: bool,
    subject_id: str | None,
) -> dict[str, Any]:
    """Build the final metadata dict, falling back to defaults / NaN."""
    out: dict[str, Any] = {}
    for field in fields:
        if field in parsed and parsed[field] is not None:
            out[field] = parsed[field]
        elif field in defaults:
            out[field] = defaults[field]
        else:
            if strict:
                raise MissingAcquisitionMetadata(
                    f"Required acquisition-metadata field '{field}' is missing "
                    f"for subject '{subject_id}' and no default was provided. "
                    "Set acquisition_metadata.strict=false to fall back to "
                    "NaN, or add the field under acquisition_metadata.defaults."
                )
            logger.warning(
                "Missing acquisition metadata field '%s' for subject '%s'; "
                "falling back to NaN (acquisition_metadata.strict=false).",
                field,
                subject_id,
            )
            out[field] = math.nan
    return out
