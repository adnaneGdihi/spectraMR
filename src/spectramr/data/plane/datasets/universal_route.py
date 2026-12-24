"""The source that serves ``UniversalMRIDataset`` on ``io_strategy="nifti"``, and what it refuses.

The route is the one owner of the source: ``PLANE_SOURCES`` maps ``nifti`` and ``nifti_paired`` to
``volume`` with ``layout="universal"`` (NIfTI) and ``dicom`` to ``dicom_series`` (DICOM), the same
table the plan builder reads. A file of the other kind's format is refused by the kind itself when
the index is built (planned refusals ``dicom_files``, ``nifti_files``); this module does not repeat
that check.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from spectramr.data.plane.datasets._source import refuse
from spectramr.data.readers.registry import resolve_reader
from spectramr.data.staging.plane_sources import PLANE_SOURCES, PlaneSource

NIFTI_SOURCE = PLANE_SOURCES["nifti"]
DICOM_SOURCE = PLANE_SOURCES["dicom"]
NIFTI_STRATEGIES = ("nifti", "paired_nifti")
_NIFTI_ROUTES = ("nifti", "nifti_paired", "dicom")


def _unreadable(path: str) -> bool:
    """Whether the facade reads ``path`` as neither DICOM nor NIfTI."""
    try:
        return resolve_reader(path).name not in ("dicom", "nifti")
    except ValueError:
        return True


def nifti_source(
    index: list[dict[str, Any]],
    paired_io_strategy: str | None,
    coil_mode: str,
    coil_plan: Any,
    maps: Any,
    route: str | None,
) -> PlaneSource:
    """The source of ``route``, after refusing by name what the nifti routes never pass and, on the
    ``dicom`` route, a file the facade cannot read. ``route`` is ``data.dataset_type``, passed by
    the instantiator; the shell never infers it, so it has no second decider."""
    if route not in _NIFTI_ROUTES:
        raise ValueError(
            f"route {route!r} is not one of {_NIFTI_ROUTES}: pass route=data.dataset_type"
        )
    source = PLANE_SOURCES[route]
    roles = ("primary_path", "target_path") if paired_io_strategy else ("primary_path",)
    paths = [str(r[k]) for r in index for k in roles if r.get(k) is not None]
    odd = [p for p in dict.fromkeys(paths) if _unreadable(p)] if source == DICOM_SOURCE else []
    unserved = [
        (name, value)
        for name, value, hit in (
            (
                "paired_io_strategy",
                paired_io_strategy,
                paired_io_strategy not in (None, *NIFTI_STRATEGIES),
            ),
            ("coil_processing_mode", coil_mode, coil_mode != "none"),
            ("coil_plan", True, coil_plan is not None),
            ("coil_maps", True, maps is not None),
            ("file_format", Path(odd[0]).suffix if odd else "", bool(odd)),
        )
        if hit
    ]
    refuse(NIFTI_SOURCE, unserved)
    return source
