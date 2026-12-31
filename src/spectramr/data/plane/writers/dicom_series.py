"""A prediction as a derived DICOM series: ``data.modes.infer.output.format: dicom``.

The library writes MR images of 16 bits with new UIDs and the image type ``DERIVED\\SECONDARY``.
This module turns the prediction to the DICOM axes and marks it as not for clinical use. With a DICOM
input, rows and columns run as they did there and the timing is its own; who the patient is, and the
study, are taken over only under ``output.dicom_identity: source``.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from spectramr.core.native_extension import extension_submodule
from spectramr.data.affine_ops import flip
from spectramr.data.plane.writers.service import WRITER
from spectramr.data.readers.dicom_volumes import DicomSource

logger = logging.getLogger(__name__)

#: DerivationDescription (0008,2111) of every series.
DERIVATION = (
    "Computed by spectraMR (research software) from an MR acquisition with a trained model. "
    "NOT FOR CLINICAL USE: not a medical device, not evaluated by any regulatory authority."
)
#: SeriesDescription (0008,103E) starts with it, where a viewer lists the series.
MARK = "NOT FOR CLINICAL USE spectraMR"
#: Display directions without a DICOM input: rows down the page and columns to the right run to the
#: patient's back and left, or to the feet.
_DOWN_THE_PAGE = np.array([1.0, 1.0, -1.0])


def _as_displayed(
    volume: np.ndarray, affine: np.ndarray, like: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """``(slice, row, column)`` and its affine with each axis run as in ``like``, by reversal only."""
    for column, axis in ((0, 1), (1, 2), (2, 0)):
        direction = affine[:3, column]
        if like is not None:
            backwards = float(direction @ like[:3, column]) < 0
        else:
            main = int(np.argmax(np.abs(direction)))
            backwards = column != 2 and direction[main] * _DOWN_THE_PAGE[main] < 0
        if backwards:
            volume, affine = flip(volume, affine, axis, column)
    return volume, affine


def write_prediction_series(
    folder: Path,
    volume: np.ndarray,
    affine: np.ndarray | None,
    *,
    channel: str = "",
    source: DicomSource | None = None,
    identity: str = "none",
) -> dict[str, Any]:
    """Write ``(H, W, D)`` or ``(1, H, W, D)`` with its RAS ``affine`` into the new ``folder``.

    ``identity="source"`` copies patient and study from ``source``. Returns the library's report
    with the number of files in place of their paths, and whose identity the series carries.

    Raises:
        ValueError: several channels in one volume, no affine, ``identity="source"`` without a
            source, or a volume the library refuses
            (not finite, sheared, a folder that holds files).
    """
    if volume.ndim == 4 and volume.shape[0] == 1:
        volume = volume[0]
    if volume.ndim != 3:
        raise ValueError(
            f"{folder}: a DICOM series holds one 3-D volume, got shape {volume.shape}; split the "
            "channels with output.multi_channel, or write nifti, h5 or npy"
        )
    if affine is None:
        raise ValueError(f"{folder}: DICOM output needs the source affine, and none is known")
    if identity == "source" and source is None:
        raise ValueError(f"{folder}: dicom_identity: source, but the input is not a DICOM series")
    if volume.dtype == np.float16:
        volume = WRITER.cast(volume, "float32")
    library = extension_submodule("DICOM output", "write", ("to_dicom_axes", "dicom_xyz_affine"))
    like = None if source is None else library.dicom_xyz_affine(source.affine)
    array, lps = _as_displayed(*library.to_dicom_axes(volume, affine), like)
    report = WRITER.write_dicom_series(
        folder,
        np.ascontiguousarray(array),
        lps,
        source=str(source.file) if identity == "source" and source is not None else None,
        acquisition=None if source is None else source.acquisition or None,
        description=f"{MARK} {channel}".strip()[:64],  # the length a LO element holds
        derivation=DERIVATION,
    )
    return {**report, "folder": str(folder), "files": len(report["files"]), "identity": identity}


def refuse_unwritable(affine: np.ndarray, source: DicomSource | None, identity: str) -> None:
    """Raise what the library would raise after the prediction: a sheared or irregular grid, or a
    source whose text or timing it cannot write. A series of 2 x 2 x 2 voxels is written and removed."""
    with tempfile.TemporaryDirectory() as folder:
        trial = np.zeros((2, 2, 2), np.float32)
        write_prediction_series(
            Path(folder) / "trial", trial, affine, source=source, identity=identity
        )


def announce_identity(sources: int) -> None:
    """One line that says which elements the written series take over from their sources."""
    copied = extension_submodule("DICOM output", "write", ("DICOM_IDENTITY",)).DICOM_IDENTITY
    logger.info(
        "output.dicom_identity: source copies from %d DICOM input(s), where present: %s",
        sources,
        ", ".join(copied),
    )


__all__ = [
    "DERIVATION",
    "MARK",
    "announce_identity",
    "refuse_unwritable",
    "write_prediction_series",
]
