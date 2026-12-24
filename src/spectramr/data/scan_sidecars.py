"""What the acquisition-metadata and DWI steps attach to a subject, read from the files beside its
image: the scan-parameter dict and vector, and the ``.bval``/``.bvec`` gradient table. Shared by the
plane steps and the torchio twins; the ``attach_*`` functions are their ``apply_transform``.
The two image-path lookups differ on purpose (``tests/unit/data/test_characterize_find_image_path_p5.py``).
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import torch

from spectramr.data.readers.acquisition_metadata import (
    MissingAcquisitionMetadata,
    _coalesce,
    _read_metadata,
)

logger = logging.getLogger(__name__)


def acquisition_image_path(subject) -> Path | None:
    """Return the first on-disk path among the subject's images.

    TorchIO stores ``image.path`` (a Path) when the image was constructed
    from a file. Subjects created from in-memory tensors have no path, so a
    dataset that builds them names its file under ``source_path`` instead.
    """
    source_path = subject.get("source_path")
    if isinstance(source_path, str | Path):
        return Path(source_path)
    for key in ("input", "mri", "image", "hr", "target"):
        img = subject.get(key)
        if img is None:
            continue
        path = getattr(img, "path", None)
        if path is not None:
            return Path(path)
    # Fallback — scan all images.
    for img in subject.get_images(intensity_only=False):
        path = getattr(img, "path", None)
        if path is not None:
            return Path(path)
    return None


#: Batch vector layout (TR_ms, TE_ms, TI_ms, alpha_rad, B0_T), as the acquisition
#: extractors and ``ScoreFieldTomographyStrategy`` read it.
_PUBLISHED_FIELDS: tuple[str, ...] = ("TR", "TE", "TI", "FA", "B0")


def _acquisition_vector(metadata: dict[str, Any], subject_id: str | None) -> torch.Tensor:
    """Pack the five scan parameters into the ``[5]`` vector; raise on any non-finite value."""
    values = [float(metadata[k]) for k in _PUBLISHED_FIELDS]
    if not all(math.isfinite(v) for v in values):
        raise MissingAcquisitionMetadata(
            f"acquisition_params for subject '{subject_id}' has a non-finite field "
            f"({dict(zip(_PUBLISHED_FIELDS, values, strict=True))}); the score-field "
            "vector needs every field. Declare it under acquisition_metadata.defaults."
        )
    tr, te, ti, fa_deg, b0 = values
    return torch.tensor([tr, te, ti, math.radians(fa_deg), b0], dtype=torch.float32)


def attach_acquisition_metadata(self, subject):
    image_path = acquisition_image_path(subject)
    parsed = _read_metadata(
        self.config.source,
        image_path,
        dict(self.config.defaults),
    )
    b_values = subject.get("b_values")
    if b_values is not None:
        # A quantitative record carries its own; ``defaults`` only stand in for a missing one.
        parsed = {**parsed, "b_value": b_values.tolist()}
    subject_id = subject.get("name") or (image_path.name if image_path is not None else None)
    metadata = _coalesce(
        parsed,
        dict(self.config.defaults),
        list(self.config.fields),
        self.config.strict,
        subject_id,
    )
    subject["acquisition_metadata"] = metadata
    if self.publish_params:
        subject["acquisition_params"] = _acquisition_vector(metadata, subject_id)
    return subject


def parse_bval_file(path: Path) -> list[float]:
    """Read a BIDS .bval file → list of b-values (s/mm²).

    The file is whitespace-separated; some vendors put all values on one
    line, others split across lines.
    """
    text = path.read_text()
    # Replace newlines with spaces, then split on any whitespace.
    tokens = text.replace("\n", " ").split()
    return [float(t) for t in tokens if t.strip()]


def parse_bvec_file(path: Path) -> list[list[float]]:
    """Read a BIDS .bvec file → list of [bx, by, bz] gradient vectors.

    BIDS spec: 3 rows x N columns, whitespace-separated. We transpose to
    a list of length N where each entry is [x, y, z].
    """
    text = path.read_text()
    rows = [
        [float(t) for t in line.split() if t.strip()] for line in text.split("\n") if line.strip()
    ]
    if len(rows) != 3:
        raise ValueError(
            f"Expected 3 rows in .bvec file {path}; got {len(rows)}. "
            "BIDS spec: rows = (x, y, z), columns = N gradient directions."
        )
    n_directions = len(rows[0])
    if any(len(r) != n_directions for r in rows):
        raise ValueError(
            f".bvec file {path} has inconsistent column counts across rows: "
            f"{[len(r) for r in rows]}."
        )
    return [[rows[0][i], rows[1][i], rows[2][i]] for i in range(n_directions)]


def _find_dwi_sidecars(image_path: Path) -> tuple[Path | None, Path | None]:
    """Return the (.bval, .bvec) sibling paths for a DWI NIfTI input."""
    stem = image_path.name
    for suffix in (".nii.gz", ".nii"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    bval = image_path.with_name(f"{stem}.bval")
    bvec = image_path.with_name(f"{stem}.bvec")
    return (bval if bval.exists() else None, bvec if bvec.exists() else None)


#: Subject-level string keys that name the file a Subject was built from,
#: consulted in order after the images' own ``path``. Needed because almost
#: every producer in this repo constructs ``tio.ScalarImage(tensor=...)``, and
#: torchio only populates ``Image.path`` for the ``ScalarImage(path)`` form --
#: which only the image-folder loader uses. On every other route
#: the sidecar rule had nothing to resolve against.
_SUBJECT_PATH_KEYS: tuple[str, ...] = (
    "source_path",
    "input_path",
    "image_path",
    "primary_path",
    "target_path",
)


def dwi_image_path(subject) -> Path | None:
    """Resolve the file a Subject was loaded from, or None.

    Two lookups, in order: the images' own ``path`` (set only when torchio
    itself read the file), then the Subject's recorded source-path keys.
    """
    for key in ("input", "mri", "image", "hr", "target"):
        img = subject.get(key)
        if img is None:
            continue
        path = getattr(img, "path", None)
        if path is not None:
            return Path(path)
    for key in _SUBJECT_PATH_KEYS:
        recorded = subject.get(key)
        if isinstance(recorded, str | Path) and str(recorded):
            return Path(recorded)
    return None


def attach_dwi_metadata(self, subject):
    if "b_values" in subject:  # A manifest record's own: its images are built without a path.
        if self.needs_vectors:
            message = (
                "LoadDWIMetadata: the arm declares bvec, but this record carries only its own "
                "b_values; the quantitative route reads no .bvec file, so b_vectors are absent."
            )
            if self.strict:
                raise ValueError(message)
            logger.warning(message)
        return subject
    image_path = dwi_image_path(subject)
    if image_path is None:
        # This transform is only appended when the arm declared
        # ``acquisition_metadata.fields: [b_value, bvec]``, so reaching here
        # means the run asked for DWI metadata and will not get it. It used
        # to return silently -- not even at ``strict=True`` -- so the ADC
        # loss and QSpaceDiffusionStrategy's angular basis went without
        # their inputs on a config that looked satisfied (pitfall #9).
        message = (
            "LoadDWIMetadata: no source file recorded on this Subject, so "
            ".bval/.bvec siblings cannot be located. The images were built "
            "with tensor= (torchio only sets Image.path when it reads the "
            f"file itself) and none of {list(_SUBJECT_PATH_KEYS)} is set. "
            "b_values/b_vectors will be absent, and any consumer of them "
            "will fail or silently degrade."
        )
        if self.strict:
            raise ValueError(message)
        logger.warning(message)
        return subject

    bval_path, bvec_path = _find_dwi_sidecars(image_path)
    if bval_path is None or bvec_path is None:
        missing = [
            name for name, found in (("bval", bval_path), ("bvec", bvec_path)) if found is None
        ]
        message = (
            f"DWI sidecars not found for {image_path}: missing "
            f"{missing}. Expected sibling .bval and .bvec files."
        )
        if self.strict:
            raise FileNotFoundError(message)
        logger.warning(message)
        return subject

    b_values = parse_bval_file(bval_path)
    b_vectors = parse_bvec_file(bvec_path)
    if len(b_values) != len(b_vectors):
        msg = (
            f"DWI sidecars inconsistent for {image_path}: "
            f"{len(b_values)} b-values but {len(b_vectors)} bvecs."
        )
        if self.strict:
            raise ValueError(msg)
        logger.warning(msg)
        return subject

    # Attach as tensors (not Python lists): the default collate then stacks
    # them to (B, N) / (B, N, 3), so QSpaceDiffusionStrategy and the ADC loss
    # receive tensors, not object lists (#350).
    subject["b_values"] = torch.as_tensor(b_values, dtype=torch.float32)
    subject["b_vectors"] = torch.as_tensor(b_vectors, dtype=torch.float32)
    subject["n_directions"] = len(b_values)
    return subject
