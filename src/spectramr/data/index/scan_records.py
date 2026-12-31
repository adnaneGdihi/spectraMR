"""A quantitative record's scan values and grids against what the config and its images state."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

from spectramr.data.encodings import read_nifti_geometry
from spectramr.data.readers.parallel_headers import map_headers
from spectramr.data.reference_volume import is_nifti_path
from spectramr.data.stage_common.reference_grid import same_grid

__all__ = [
    "RECORD_SERIES",
    "RecordSeries",
    "as_values",
    "check_same_grid",
    "check_scan_values",
    "checked_values",
    "inline_defaults",
    "record_images",
    "record_series",
]


class RecordSeries(NamedTuple):
    """Where a record's own scan values go: their batch key and ``acquisition_metadata`` field.
    ``sidecar`` is the file that may state them instead of the record."""

    batch_key: str
    field: str
    sidecar: str | None = None


#: Record key -> the scan values, one per image, that may differ between records. ``offsets_ppm`` is
#: also the scanner twin's key: ppm from the nominal water line, positive downfield.
RECORD_SERIES = {
    "b_values": RecordSeries("b_values", "b_value", ".bval"),
    "post_label_delay_ms": RecordSeries("post_label_delay_ms", "PLD"),
    "asl_label": RecordSeries("asl_label", "asl_label"),
    "saturation_offset_ppm": RecordSeries("offsets_ppm", "offset_ppm"),
}

#: Record key -> the ``data.acquisition_metadata.defaults`` field it must repeat.
_FIELDS = {
    "echo_time_ms": "TE",
    "repetition_time_ms": "TR",
    "inversion_time_ms": "TI",
    "flip_angle_deg": "FA",
    "field_strength_t": "B0",
    "mt_state": "mt_state",
    "label_duration_ms": "LD",
    **{key: series.field for key, series in RECORD_SERIES.items()},
}

#: A field whose largest value is outside these bounds is in another unit.
_BOUNDS = {
    "TE": (0.5, math.inf, "ms"),
    "TR": (0.5, math.inf, "ms"),
    "TI": (10.0, math.inf, "ms"),
    "PLD": (10.0, math.inf, "ms"),
    "LD": (10.0, math.inf, "ms"),
    "FA": (math.pi, math.inf, "degrees"),
    "B0": (0.0, 25.0, "tesla"),
}
#: The only values of a field that names a state.
_STATES = {"asl_label": (1.0, -1.0), "mt_state": (0.0, 1.0)}


def as_values(raw: Any) -> list[float]:
    """One value or a list of them as floats; a number may be written as text."""
    many = isinstance(raw, Sequence) and not isinstance(raw, str)
    return [float(v) for v in (raw if many else [raw])]


def inline_defaults(block: Any) -> dict[str, Any]:
    """The values ``data.acquisition_metadata`` states in the config itself, else none."""
    if block is None or not block.enabled or block.source != "yaml_inline":
        return {}
    return dict(block.defaults)


def checked_values(field: str, raw: Any, where: str) -> list[float]:
    """``raw`` as floats, one per image; ``where`` names its place in the error.

    Raises:
        ValueError: when a value is not finite, is no state of ``field``, is a negative b-value or
            delay, or can only be in another unit.
    """
    values = as_values(raw)
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError(f"{where} must be finite numbers, got {raw}.")
    if field in _STATES and (other := sorted(set(values) - set(_STATES[field]))):
        raise ValueError(f"{where} holds {other}: each value is one of {_STATES[field]}.")
    if field in ("b_value", "PLD", "LD") and min(values) < 0:
        raise ValueError(f"{where} must be >= 0, got {raw}.")
    low, high, unit = _BOUNDS.get(field, (0.0, math.inf, ""))
    if max(values) > high or 0 < max(values) < low:
        raise ValueError(f"{where} is {values}: state it in {unit}.")
    return values


def record_series(record: dict[str, Any]) -> dict[str, list[float]]:
    """``{batch key: values}`` of the scan values a record states for its own images."""
    subject = record.get("subject_id")
    return {
        series.batch_key: checked_values(
            series.field, record[key], f"Quantitative record {subject!r}: {key}"
        )
        for key, series in RECORD_SERIES.items()
        if record.get(key) is not None
    }


def record_images(record: dict[str, Any]) -> int | None:
    """How many images ``input_paths`` holds: one per file, or the volumes of a single file by its
    header. ``None`` when that file cannot be read here."""
    paths = [str(p) for p in record.get("input_paths") or []]
    if len(paths) != 1:
        return len(paths) or None
    if not is_nifti_path(paths[0]) or not Path(paths[0]).is_file():
        return None
    return int(read_nifti_geometry(paths[0])[0][0])


def check_scan_values(block: Any, index: list[dict[str, Any]]) -> None:
    """Raise when a record states a scan value the config states otherwise, in value or order,
    lacks one that ``fields`` leaves to the records, or holds another number of them than images.

    A value the config does not state is not compared: a method that reads it requires it.
    """
    stated = inline_defaults(block)
    named = block.fields if block is not None and block.enabled else ()
    for key, (_, field, sidecar) in RECORD_SERIES.items():
        lacks = [r.get("subject_id") for r in index if r.get(key) is None]
        if field in named and field not in block.defaults and lacks and sidecar is None:
            raise ValueError(
                f"data.acquisition_metadata.fields names {field}, defaults state none, and "
                f"{len(lacks)} record(s) hold no {key} (first: {lacks[0]!r})."
            )
    stating = [r for r in index if any(r.get(key) is not None for key in RECORD_SERIES)]
    held = zip(stating, map_headers(record_images, stating), strict=True)
    for (record, images), key in itertools.product(held, RECORD_SERIES):
        if (own := record.get(key)) is None:
            continue
        count = len(as_values(own))
        if images not in (None, count):
            raise ValueError(
                f"Quantitative record {record.get('subject_id')!r} lists {count} {key} for "
                f"{images} images in input_paths: state one per image."
            )
    for record, (key, field) in itertools.product(index, _FIELDS.items()):
        if record.get(key) is None or field not in stated:
            continue
        got, said = as_values(record[key]), as_values(stated[field])
        if len(got) != len(said) and 1 in (len(got), len(said)):  # one value for every image
            got, said = (v * max(len(got), len(said)) if len(v) == 1 else v for v in (got, said))
        if len(got) != len(said) or any(
            not math.isclose(a, b, rel_tol=1e-3) for a, b in zip(got, said, strict=True)
        ):
            raise ValueError(
                f"Quantitative record {record.get('subject_id')!r} has {key} {record[key]} and "
                f"data.acquisition_metadata.defaults.{field} states {stated[field]}. "
                "Both list the images in the order of input_paths."
            )


def check_same_grid(paths: list[str]) -> None:
    """Raise unless every NIfTI file lies on the voxels of the first: one shape, and every corner
    of the volume where the first has it (``reference_grid.same_grid``).

    The headers are read, because the served item carries the first image's affine throughout.
    Files of other formats are not compared.
    """
    files = [p for p in paths if is_nifti_path(p)]
    if not files or files[0] != paths[0]:
        return
    (_, *shape), affine = read_nifti_geometry(files[0])
    for path in files[1:]:
        (_, *other), theirs = read_nifti_geometry(path)
        if other != shape:
            raise ValueError(
                f"{path} has shape {tuple(other)} and {files[0]} {tuple(shape)}: put both on one "
                "grid."
            )
        if not same_grid(shape, affine, theirs):
            raise ValueError(
                f"{path} is not on the grid of {files[0]} by their headers "
                f"(affines {theirs.tolist()} and {affine.tolist()}): resample it, or correct "
                "its header."
            )
