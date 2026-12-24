"""A quantitative record's scan values and grids against what the config and its images state."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from spectramr.data.encodings import read_nifti_geometry

__all__ = ["as_values", "check_same_grid", "check_scan_values", "inline_defaults"]

#: Record key -> the ``data.acquisition_metadata.defaults`` field it must repeat.
_FIELDS = {
    "echo_time_ms": "TE",
    "repetition_time_ms": "TR",
    "inversion_time_ms": "TI",
    "flip_angle_deg": "FA",
    "b_values": "b_value",
}


def as_values(raw: Any) -> list[float]:
    """One value or a list of them as floats; a number may be written as text."""
    many = isinstance(raw, Sequence) and not isinstance(raw, str)
    return [float(v) for v in (raw if many else [raw])]


def inline_defaults(block: Any) -> dict[str, Any]:
    """The values ``data.acquisition_metadata`` states in the config itself, else none."""
    if block is None or not block.enabled or block.source != "yaml_inline":
        return {}
    return dict(block.defaults)


def check_scan_values(block: Any, index: list[dict[str, Any]]) -> None:
    """Raise when a record states a scan value the config states otherwise, in value or order.

    A value the config does not state is not compared: a method that reads it requires it.
    """
    stated = inline_defaults(block)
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
    of the volume within a twentieth of a voxel, which header rounding never reaches.

    The headers are read, because the served item carries the first image's affine throughout.
    Files of other formats are not compared.
    """
    files = [p for p in paths if p.endswith((".nii", ".nii.gz"))]
    if not files or files[0] != paths[0]:
        return
    (_, *shape), affine = read_nifti_geometry(files[0])
    corners = np.array([(*c, 1.0) for c in itertools.product(*((0, n - 1) for n in shape))])
    voxel = np.linalg.norm(affine[:3, :3], axis=0).min()
    for path in files[1:]:
        (_, *other), theirs = read_nifti_geometry(path)
        if other != shape:
            raise ValueError(
                f"{path} has shape {tuple(other)} and {files[0]} {tuple(shape)}: put both on one "
                "grid."
            )
        apart = np.linalg.norm((corners @ (theirs - affine).T)[:, :3], axis=1).max()
        if not apart <= 0.05 * voxel:
            raise ValueError(
                f"{path} lies {apart:.3g} mm from the grid of {files[0]} by their headers "
                f"(affines {theirs.tolist()} and {affine.tolist()}): resample it, or correct "
                "its header."
            )
