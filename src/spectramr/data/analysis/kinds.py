"""The kinds of value an analysis passes between steps, and the one file format of each.

A step's ports name kinds, so a chain that cannot work is refused before anything is read. Images
are NIfTI with the axes of the file: ``(X, Y, Z)`` and then time, direction or component.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from spectramr.config.schemas.analysis import AnalysisInput
from spectramr.data.analysis import files, images

__all__ = ["KINDS", "Kind", "get_kind"]


@dataclass(frozen=True)
class Kind:
    """``read(spec, path, device)`` and ``write(path, value)``; None where a kind has no reader or
    writer. ``extras`` are the input fields it takes beside the path, ``required`` those it cannot
    do without. ``timed`` says that the last axis is time, or may be."""

    name: str
    about: str
    suffixes: tuple[str, ...]
    read: Callable[[AnalysisInput, Path, Any], Any] | None = None
    write: Callable[[Path, Any], None] | None = None
    image: images.Layout | None = None
    extras: frozenset[str] = field(default_factory=frozenset)
    required: frozenset[str] = field(default_factory=frozenset)
    timed: bool = False


def _image(
    name: str,
    about: str,
    values: str,
    *axes: int,
    extras: tuple[str, ...] = (),
    timed: bool = False,
) -> Kind:
    layout = images.Layout(name, images.VALUES[values], axes)
    return Kind(
        name, about, images.SUFFIXES, layout.read, layout.write, layout, frozenset(extras),
        timed=timed,
    )  # fmt: skip


KINDS: dict[str, Kind] = {
    kind.name: kind
    for kind in (
        _image("volume", "one real volume (X, Y, Z)", "real", 3),
        _image("series", "real volumes over time or direction (X, Y, Z, N)", "real", 4,
               extras=("tr_s",), timed=True),
        _image("labels", "whole numbers (X, Y, Z), 0 for none", "whole", 3),
        _image("label_series", "labels over time (X, Y, Z, T)", "whole", 4, timed=True),
        _image("mask", "0 or 1 (X, Y, Z)", "mask", 3),
        _image("mask_series", "a mask over time (X, Y, Z, T)", "mask", 4, timed=True),
        _image("displacement", "LPS mm (X, Y, Z, 3)", "real", 4),
        _image("components", "vectors or tensors (X, Y, Z, C)", "real", 4),
        _image("harmonics", "even spherical harmonics of a fibre distribution (X, Y, Z, N)",
               "real", 4),
        _image("peaks", "fibre directions times amplitude, LPS (X, Y, Z, 3 x count)", "real", 4),
        _image("wave_images", "phase in rad over wave offsets (X, Y, Z, T[, C])", "real", 4, 5),
        _image("wave", "a complex harmonic (X, Y, Z[, C])", "complex", 3, 4),
        Kind("table", "columns with a header line; n/a for a missing cell", (".tsv",),
             files.read_table, files.write_table),
        Kind("json", "one JSON object", (".json",),
             files.read_json, files.write_json),
        Kind("response", "a fibre response: {\"coefficients\": [...]}", (".json",),
             files.read_response, files.write_response),
        Kind("gradients", "b-values, and with bvec the directions as FSL writes them", (".bval",),
             files.read_gradients, files.write_gradients, None,
             frozenset({"bvec"}), frozenset({"bvec"})),
        Kind("transform", "an ITK text transform, fixed to moving", (".tfm", ".txt"),
             files.read_transform, files.write_transform),
        Kind("sequence", "a Pulseq file", (".seq",), files.read_sequence),
        Kind("streamlines", "an MRtrix track file", (".tck",), None, files.write_streamlines),
        Kind("pulse", "RF samples: rf_hz (complex) and dt_s", (".npz",), None, files.write_pulse),
    )
}  # fmt: skip


def get_kind(name: str) -> Kind:
    """The kind ``name``; an unknown one raises, listing the known ones."""
    if name not in KINDS:
        raise ValueError(f"unknown kind {name!r}; known: {sorted(KINDS)}")
    return KINDS[name]
