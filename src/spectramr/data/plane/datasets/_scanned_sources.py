"""The records behind ``data.scanner_twin.scan``: who is in which set and what their files hold."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import torch

from spectramr.data.index.manifest_v1 import load_v1
from spectramr.data.io_strategies import read_h5_dataset_native
from spectramr.data.ismrmrd_header import read_ismrmrd_header
from spectramr.data.readers import containers
from spectramr.data.splits.strategy_table import random_strategy

__all__ = ["people_of", "read_slice"]

#: The split sides of the crate, by the name the twin's sets have.
_SIDES = ("train", "probe", "heldout")
#: A header field this far from scan.field_t is another field.
_FIELD_TOLERANCE = 0.1


def _header(path: str) -> dict[str, Any]:
    raw = containers.read_ismrmrd_header(path)
    if raw is None:
        raise ValueError(f"scanner_twin.scan: {path} has no ISMRMRD header")
    return read_ismrmrd_header(raw)


def people_of(config: Any, anatomy: str, seed: int) -> dict[str, list[tuple[str, dict[str, str]]]]:
    """``{set: [(subject, {contrast: file})]}`` of ``anatomy``, split by subject with ``seed``.

    A person enters with every contrast the source names, at ``field_t``; the first repetition of
    each is used.
    """
    scan = config.scan
    source = scan.sources[anatomy]
    index = load_v1(
        source.manifest or source.root,
        knob=f"data.scanner_twin.scan.sources.{anatomy}",
        strategy=random_strategy(scan.probe_fraction, scan.heldout_fraction),
        seed=seed,
        naming="release",
        profile=source.profile,
    )
    out: dict[str, list[tuple[str, dict[str, str]]]] = {}
    for name, side in zip(_SIDES, index.sides(), strict=True):
        people: dict[str, dict[str, str]] = {}
        for record in sorted(side, key=lambda r: r["relative_path"]):
            path = record["primary_path"]
            if source.contrast_key == "manifest":
                contrast = record.get("contrast")
            else:
                contrast = containers.read_attrs(path).get("acquisition")
            if contrast in source.contrasts:
                people.setdefault(str(record["subject_id"]), {}).setdefault(
                    cast(str, contrast), path
                )
        out[name] = [
            (subject, files)
            for subject, files in sorted(people.items())
            if len(files) == len(source.contrasts) and _at_field(files, scan.field_t)
        ]
        if not out[name]:
            raise ValueError(
                f"scanner_twin.scan.sources.{anatomy}: no person of the {name} set has "
                f"{sorted(source.contrasts)} at {scan.field_t:g} T"
            )
    return out


def _at_field(files: dict[str, str], field_t: float) -> bool:
    for path in files.values():
        measured = _header(path)["system_field_strength_T"]
        if measured is None:
            raise ValueError(f"scanner_twin.scan: {path} states no field strength")
        if abs(measured - field_t) > _FIELD_TOLERANCE * field_t:
            return False
    return True


def read_slice(path: str, index: int) -> tuple[torch.Tensor, tuple[float, float]]:
    """Slice ``index`` of the magnitude reconstruction, float32, and its voxel ``(y, x)`` in mm."""
    volume = read_h5_dataset_native(Path(path), "reconstruction_rss", index).array
    image = volume.reshape(volume.shape[-2:]).float()
    header = _header(path)
    matrix, fov = header["recon_matrix"], header["recon_fov_mm"]
    if matrix is None or fov is None:
        raise ValueError(f"scanner_twin.scan: {path} states no recon matrix and field of view")
    # A stored image is a centre crop of the header's grid: the voxel is the header's.
    return image, (fov[1] / matrix[1], fov[0] / matrix[0])
