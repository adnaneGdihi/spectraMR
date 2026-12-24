"""Which volumes a quality match reads, and how each one's geometry is measured.

Both sides of the match, and every path-to-geometry read, go through this module, so the
strategy holds no file-format branches. Manifest parsing lives here as well: the
strategy and the selectors share one reader.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from spectramr.data.index.paired_partition import base_contrast
from spectramr.data.reference_volume import (
    is_nifti_path,
    load_reference_volume,
    read_nifti_sidecar,
)
from spectramr.infrastructure.physics.acquisition_params import (
    AcquisitionParams,
    acquisition_from_sidecar,
    read_acquisition_params,
)
from spectramr.infrastructure.physics.quality_descriptors import read_spacing_mm

logger = logging.getLogger(__name__)

__all__ = [
    "acquisition_and_weighting",
    "acquisition_of_path",
    "contrast_matches",
    "hq_source_paths",
    "load_reference_volume",
    "manifest_records",
    "pair_weighting",
    "record_path",
    "ref_spacing_mm",
    "select_paths",
    "split_pairs",
]


def manifest_records(manifest_path: Path | str) -> list[dict[str, Any]]:
    """The records of a manifest v1 (one crate read), or RAISE (missing, a pickle, not v1).

    Their ``primary_path`` and ``target_path`` are absolute: the crate joins them onto the
    manifest's root. See :func:`cohort_volume_paths` on tolerance.
    """
    from spectramr.data.index.manifest_v1 import read_v1

    return read_v1(manifest_path, knob="quality_matching manifest").records


#: Record keys holding a loadable path, in the order they are tried.
ABSOLUTE_PATH_KEYS = ("primary_path", "path", "file", "image")


def contrast_matches(record: dict[str, Any], contrast: str | None) -> bool:
    """Contrast filter on the base name: any case, field tag ignored (``t1w`` keeps ``T1w_64mT``)."""
    return contrast is None or base_contrast(record.get("contrast", "")) == base_contrast(contrast)


#: The BIDS ``acq-`` entity of the high-field side of a field pair (owner ruling 2026-12-17);
#: the low-field side is the plain acquisition (no entity). A localizer, a low-res or any other
#: acquisition never pairs.
HIGH_FIELD_ACQ = "highres"


def acquisition_and_weighting(contrast: str) -> tuple[str | None, str]:
    """``(acq entity, weighting)`` of a contrast name: ``acq-highres_T2w_3T`` -> ``("highres", "T2W")``."""
    parts = base_contrast(contrast).split("_")
    acq = [p.removeprefix("ACQ-").lower() for p in parts if p.startswith("ACQ-")]
    weighting = "_".join(p for p in parts if not p.startswith("ACQ-"))
    return "_".join(acq) or None, weighting


def pair_weighting(record: dict[str, Any], *, high_field: bool) -> str | None:
    """The weighting ``record`` pairs on as the high- or low-field side, or ``None`` if it never pairs."""
    acq, weighting = acquisition_and_weighting(record.get("contrast", ""))
    return weighting if acq == (HIGH_FIELD_ACQ if high_field else None) else None


def record_path(record: dict[str, Any]) -> str | None:
    """A loadable path for one record: its first :data:`ABSOLUTE_PATH_KEYS` value.

    ``relative_path`` is never read: it is the manifest's root-free fragment, and opening it
    would resolve against the working directory.
    """
    for key in ABSOLUTE_PATH_KEYS:
        value = record.get(key)
        if value:
            return str(value)
    return None


def select_paths(
    manifest_path: Path | str,
    *,
    field_t: float | None = None,
    contrast: str | None = None,
    tol: float = 1e-6,
) -> list[str]:
    """Volume paths filtered by field strength and/or contrast, or RAISE when none match.

    An unfiltered call returns every record, as ``cohort_volume_paths`` does. A filter
    that matches nothing raises: an empty selection would fit against zero volumes.
    """
    records = manifest_records(manifest_path)
    hits = [
        p
        for r in records
        if field_t is None
        or abs(float(r.get("field_strength", float("nan"))) - float(field_t)) <= tol
        if contrast_matches(r, contrast)
        if (p := record_path(r)) is not None
    ]
    if not hits:
        raise ValueError(
            f"no volumes in {manifest_path!r} match field_t={field_t}, contrast={contrast!r}. "
            f"Fields present: {sorted({float(r['field_strength']) for r in records if 'field_strength' in r})}."
        )
    return hits


def hq_source_paths(
    *,
    pair_layout: str | None,
    field_pairs: Sequence[tuple[str, str]] | None,
    hq_manifest: str | None,
    source_field_t: float | None,
    contrast: str | None,
) -> list[str] | None:
    """The high-quality volumes the fit and the synthesis read, or ``None`` if undeclared.

    Paired arms take the HQ side of the pairs they already selected: the TARGET of an
    explicit restoration manifest, the source-field side of a field-keyed cohort.
    Unpaired arms select from the manifest by field and contrast. ``None`` means the
    arm declared no manifest, and the caller falls back to the loader's batch.
    """
    if field_pairs is not None:
        if pair_layout == "explicit":
            return [hq for hq, _lq in field_pairs]
        return [src for src, _dst in field_pairs]
    if not hq_manifest:
        return None
    return select_paths(hq_manifest, field_t=source_field_t, contrast=contrast)


def ref_spacing_mm(path: str, ref: dict[str, Any]) -> tuple[float, float, float]:
    """``(slice, row, col)`` mm of one loaded reference volume.

    NIfTI carries its spacing in the affine (``spacing_mm``). An h5 carries an ISMRMRD
    header, from which the spacing is read; an unreadable header raises rather than
    defaulting to 1 mm.
    """
    if ref.get("spacing_mm") is not None:
        return tuple(float(v) for v in ref["spacing_mm"])  # type: ignore[return-value]
    if ref.get("header") is None:
        raise ValueError(f"{path}: no affine and no ISMRMRD header, so no voxel spacing.")
    return read_spacing_mm(ref["header"], ref["data"])


def acquisition_of_path(path: str) -> AcquisitionParams:
    """Acquisition parameters of one volume: its header (h5) or its sidecar (NIfTI).

    A NIfTI reads only the JSON sidecar, not the voxels. Raises when either is absent.
    """
    if is_nifti_path(path):
        return acquisition_from_sidecar(read_nifti_sidecar(path))
    return read_acquisition_params(load_reference_volume(path)["header"])


def split_pairs(
    pairs: Sequence[tuple[str, str]],
    held_out_fraction: float,
    *,
    seed: int,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """``(fit_pairs, held_out_pairs)``: a seeded, subject-level hold-out.

    One pair is one subject, so holding out pairs holds out subjects. Raises unless at
    least one pair is left to fit on and at least one to score.
    """
    if not 0.0 < held_out_fraction < 1.0:
        raise ValueError(f"held_out_fraction must lie in (0, 1); got {held_out_fraction}")
    ordered = sorted(pairs)
    n_held = round(len(ordered) * held_out_fraction)
    if n_held < 1 or n_held >= len(ordered):
        raise ValueError(
            f"held_out_fraction {held_out_fraction} over {len(ordered)} pair(s) leaves "
            f"{len(ordered) - n_held} to fit on and {n_held} to score; both must be at "
            "least one."
        )
    held_idx = set(random.Random(seed).sample(range(len(ordered)), n_held))
    fit = [p for i, p in enumerate(ordered) if i not in held_idx]
    held = [p for i, p in enumerate(ordered) if i in held_idx]
    return fit, held
