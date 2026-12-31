"""Which loader reads the inputs of ``spectramr infer``, and which inputs an arm refuses.

DICOM and NIfTI state one scan in different axis orders, so a network meets a mirrored image when it
is given the format it was not trained on. ``canonical_orientation`` removes the difference: an arm
that declares it takes either format, and one that does not takes its own.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from spectramr.config.schemas.data.constants import DICOM_DATASET_TYPE
from spectramr.data.chain.registry import get_transform
from spectramr.data.index.inference_manifest import INFERENCE_ROUTES, route_for
from spectramr.data.scan_import.convert import DICOM, is_kspace

__all__ = ["PLACED", "input_kind", "steps_off_the_scan", "turns_inputs"]

#: Output formats that need the geometry a raw file's readers do not give.
PLACED = ("nifti", "dicom")
_TURN = "canonical_orientation"
_NIFTI_TYPE = "nifti_paired"


def turns_inputs(config: Any) -> bool:
    """Whether the arm turns every image to RAS+ (``data.processing.transforms``)."""
    return any(t.name == _TURN for t in config.data.processing.transforms or ())


def steps_off_the_scan(config: Any) -> list[str]:
    """The declared steps after which an image no longer has the voxels of the scan. A turn is undone
    when the output is written, so it is not one."""
    names = [t.name for t in config.data.processing.transforms or ()]
    return [n for n in names if n != _TURN and getattr(get_transform(n).cls, "regrids", False)]


def input_kind(config: Any, readers: Mapping[Path, str | None]) -> str:
    """The dataset type whose loader serves the inputs, ``readers`` holding the scanner format of each
    and None for a file the loaders read.

    Raises:
        ValueError: k-space for an image arm or images for a k-space one, DICOM beside other files,
            a format whose direction the arm was not trained on, or raw k-space whose output needs
            a geometry.
    """
    dataset_type = str(getattr(config.data.dataset_type, "value", config.data.dataset_type))
    route = route_for(dataset_type)
    for path, reader in readers.items():
        if reader is not None:
            _refuse_other_domain(config, dataset_type, route.reads_kspace, path, reader)
    if route.reads_kspace:
        return dataset_type
    dicom = [p for p, reader in readers.items() if reader == DICOM]
    other = [p for p, reader in readers.items() if reader != DICOM]
    if dicom and other:
        raise ValueError(
            f"{dicom[0]} is DICOM and {other[0]} is not: one run reads one of the two, so give them "
            "to two runs"
        )
    if bool(dicom) == route.reads_dicom:
        return dataset_type
    if not turns_inputs(config):
        given, trained = ("DICOM", "NIfTI") if dicom else ("not DICOM", "DICOM")
        raise ValueError(
            f"{(dicom or other)[0]} is {given}, and this arm (data.dataset_type {dataset_type!r}) was "
            f"trained on the axis directions of {trained} files: the network would see the scan "
            f"mirrored. An arm that declares {{name: {_TURN}}} in data.processing.transforms, for "
            "training and here, takes both."
        )
    return DICOM_DATASET_TYPE if dicom else _NIFTI_TYPE


def _refuse_other_domain(
    config: Any, dataset_type: str, reads_kspace: bool, path: Path, reader: str
) -> None:
    kspace = is_kspace(reader)
    if reads_kspace != kspace:
        served = [t for t, r in INFERENCE_ROUTES.items() if r.reads_kspace == kspace]
        raise ValueError(
            f"{path} is a {reader} file, which holds {'k-space' if kspace else 'images'}; an arm "
            f"of data.dataset_type {dataset_type!r} does not read them (it takes {served})"
        )
    output = config.data.modes.infer.output
    if kspace and output is not None and output.format in PLACED:
        raise ValueError(
            f"{path} is a {reader} file, whose geometry is not read, and "
            f"data.modes.infer.output.format: {output.format} needs one. Write h5 or npy."
        )
