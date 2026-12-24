"""The manifest v1 of the input files ``spectramr infer`` is pointed at.

``spectramr_io`` writes it (``manifest_from_files``) under the dataset profile the arm's
``data.dataset_type`` names in :data:`INFERENCE_ROUTES`; every other dataset type is refused
by name. Each input's contrast is the one of the arm's ``data.pairing.contrasts`` its file name
carries, and record paths are relative to the inputs' common directory.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from spectramr.data.index.m4raw_identity import parse_m4raw_file_id
from spectramr.data.index.manifest_v1 import write_v1


def _m4raw_identity(path: Path) -> dict[str, Any]:
    ident = parse_m4raw_file_id(path.stem)
    return {"subject_id": ident.subject, **({"repetition": ident.repetition} if ident.repetition else {})}


def _file_is_subject(path: Path) -> dict[str, Any]:
    return {"subject_id": path.stem}


#: dataset_type -> (the crate profile its inference manifest is written as, the identity
#: columns read off one input's file name).
INFERENCE_ROUTES: dict[str, tuple[str, Callable[[Path], dict[str, Any]]]] = {
    "m4raw": ("m4raw_data_slicechunked", _m4raw_identity),
    "kspace": ("brain_fastmri", _file_is_subject),
    "image": ("brain_fastmri", _file_is_subject),
}


@dataclass(frozen=True)
class InferenceIndex:
    """The written manifest and the resolved input files it lists, in input order."""

    path: Path
    inputs: list[Path]


def route_for(dataset_type: str) -> tuple[str, Callable[[Path], dict[str, Any]]]:
    """The crate profile and the identity reader of ``dataset_type``'s inference manifest.

    Raises:
        ValueError: ``dataset_type`` has no inference index route.
    """
    if dataset_type not in INFERENCE_ROUTES:
        raise ValueError(
            f"dataset_type={dataset_type!r} has no inference index route. Supported: "
            f"{sorted(INFERENCE_ROUTES)}. Its loader crawls a directory or reads a paired "
            "partition, not an index file."
        )
    return INFERENCE_ROUTES[dataset_type]


def contrast_of(path: Path, declared: Sequence[str]) -> str:
    """The declared contrast ``path``'s name carries (the longest when several do).

    Raises:
        ValueError: none, or two of the same length, match.
    """
    name = path.stem.upper()
    hits = sorted((c for c in declared if c.upper() in name), key=len, reverse=True)
    if not hits or (len(hits) > 1 and len(hits[0]) == len(hits[1])):
        raise ValueError(
            f"{path.name}: its name carries {hits or 'none'} of the arm's data.pairing.contrasts "
            f"{list(declared)}; an inference input must name exactly one declared contrast."
        )
    return hits[0]


def _inputs(dataset_type: str, input_paths: Sequence[str | Path]) -> list[Path]:
    if not input_paths:
        raise ValueError("No input files to index.")
    paths = []
    for raw in input_paths:
        path = Path(raw).resolve()
        if path.suffix != ".h5":
            raise ValueError(f"{path}: dataset_type={dataset_type!r} reads .h5 inputs only.")
        if not path.is_file():
            raise FileNotFoundError(f"Input file not found: {path}")
        paths.append(path)
    return paths


def write_inference_manifest(
    config: Any, input_paths: Sequence[str | Path], out: str | Path
) -> InferenceIndex:
    """Write the crate's manifest v1 of ``input_paths`` to ``out``.

    Raises:
        ValueError: the dataset type has no route, the arm declares no ``data.pairing.contrasts``,
            an input is not ``.h5`` or names no single declared contrast, or the crate refuses a row.
        FileNotFoundError: an input file does not exist.
    """
    dataset_type = str(getattr(config.data.dataset_type, "value", config.data.dataset_type))
    profile, identity = route_for(dataset_type)
    declared = list(config.data.pairing.contrasts or [])
    if not declared:
        raise ValueError(
            f"spectramr infer over dataset_type={dataset_type!r} writes each input's contrast "
            "into its manifest, and the arm declares none: set data.pairing.contrasts."
        )
    paths = _inputs(dataset_type, input_paths)
    root = Path(os.path.commonpath([p.parent for p in paths]))
    rows = [
        {
            "path": p.relative_to(root).as_posix(),
            "contrast": contrast_of(p, declared),
            **identity(p),
        }
        for p in paths
    ]
    return InferenceIndex(write_v1("manifest_from_files", root, profile, rows, out), paths)


def source_affine(path: str | Path) -> np.ndarray | None:
    """The affine an output should carry for this input, or ``None`` when the file has none.

    NIfTI inputs carry their own. An h5 input carries one only under an ``affine`` dataset;
    the h5 readers otherwise substitute identity, which would be a fabricated geometry.
    """
    src = Path(path)
    if src.name.endswith((".nii", ".nii.gz")):
        from spectramr.data.readers import read_headers

        return np.asarray(read_headers(src)[0].affine, dtype=np.float64)
    if src.suffix == ".h5":
        from spectramr.data.io_strategies import read_h5_dataset_native
        from spectramr.data.readers.containers import has_member

        if has_member(src, "affine"):
            return np.asarray(read_h5_dataset_native(src, "affine").array.numpy(), dtype=np.float64)
        return None
    raise ValueError(f"source_affine: unsupported input {src.name!r} (expected .h5 or NIfTI).")


__all__ = [
    "INFERENCE_ROUTES",
    "InferenceIndex",
    "contrast_of",
    "route_for",
    "source_affine",
    "write_inference_manifest",
]
