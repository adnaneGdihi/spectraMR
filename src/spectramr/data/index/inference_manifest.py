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
from spectramr.data.readers.formats import sniff_dicom
from spectramr.data.readers.volume_geometry import shape_and_affine
from spectramr.data.reference_volume import is_nifti_path


def _m4raw_identity(path: Path) -> dict[str, Any]:
    ident = parse_m4raw_file_id(path.stem)
    return {
        "subject_id": ident.subject,
        **({"repetition": ident.repetition} if ident.repetition else {}),
    }


def _file_is_subject(path: Path) -> dict[str, Any]:
    return {"subject_id": path.stem}


def _nifti_is_subject(path: Path) -> dict[str, Any]:
    return {"subject_id": path.name.removesuffix(".gz").removesuffix(".nii")}




@dataclass(frozen=True)
class Route:
    """How one dataset type's inference manifest is written."""

    profile: str  # the crate profile the manifest is written as
    identity: Callable[[Path], dict[str, Any]]  # identity columns from one file name
    #: File name endings of the inputs; none for DICOM, which is known by its content.
    suffixes: tuple[str, ...] = (".h5",)
    #: False: the contrast column is the input contrast's name, not a declared contrast.
    named_contrast: bool = True
    #: The dataset type the inputs are read as without a target, for a type that trains on pairs.
    read_as: str | None = None

    @property
    def reads_kspace(self) -> bool:
        return ".h5" in self.suffixes

    @property
    def reads_dicom(self) -> bool:
        return not self.suffixes


#: dataset_type -> its route.
INFERENCE_ROUTES: dict[str, Route] = {
    "m4raw": Route("m4raw_data_slicechunked", _m4raw_identity),
    "kspace": Route("brain_fastmri", _file_is_subject),
    "image": Route("brain_fastmri", _file_is_subject),
    "nifti_paired": Route("flat_nifti", _nifti_is_subject, (".nii", ".nii.gz"), False, "nifti"),
    "dicom": Route("dicom_folders", _file_is_subject, (), False, "dicom"),
}


@dataclass(frozen=True)
class InferenceIndex:
    """The written manifest and the resolved inputs it lists, in input order; ``volumes`` names the
    volume of each DICOM one."""

    path: Path
    inputs: list[Path]
    volumes: list[str | None]
    #: The dataset type the inference copy of the config reads it as; None: the arm's own.
    read_as: str | None = None

    @property
    def served(self) -> set[tuple[str, str | None]]:
        return {(str(p), v) for p, v in zip(self.inputs, self.volumes, strict=True)}


def route_for(dataset_type: str) -> Route:
    """The route of ``dataset_type``'s inference manifest.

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


def _inputs(dataset_type: str, route: Route, input_paths: Sequence[str | Path]) -> list[Path]:
    if not input_paths:
        raise ValueError("No input files to index.")
    paths = []
    for raw in input_paths:
        path = Path(raw).resolve()
        if route.suffixes and not path.name.endswith(route.suffixes):
            raise ValueError(
                f"{path}: dataset_type={dataset_type!r} reads {' / '.join(route.suffixes)} inputs only."
            )
        if not (path.exists() if route.reads_dicom else path.is_file()):
            raise FileNotFoundError(f"Input file not found: {path}")
        if route.reads_dicom and path not in paths and not sniff_dicom(path):
            raise ValueError(f"{path}: dataset_type={dataset_type!r} reads DICOM inputs only.")
        paths.append(path)
    return paths


def write_inference_manifest(
    config: Any,
    input_paths: Sequence[str | Path],
    out: str | Path,
    volumes: Sequence[str | None] | None = None,
    dataset_type: str | None = None,
) -> InferenceIndex:
    """Write the crate's manifest v1 of ``input_paths`` to ``out``; ``volumes`` names the volume of
    each input that is a DICOM folder, and ``dataset_type`` the loader that reads them where it is not
    the arm's own.

    Raises:
        ValueError: the dataset type has no route, the arm declares no ``data.pairing.contrasts``,
            an input is not ``.h5`` or names no single declared contrast, or the crate refuses a row.
        FileNotFoundError: an input file does not exist.
    """
    if dataset_type is None:
        dataset_type = str(getattr(config.data.dataset_type, "value", config.data.dataset_type))
    route = route_for(dataset_type)
    declared = list(config.data.pairing.contrasts or [])
    if not declared and route.named_contrast:
        raise ValueError(
            f"spectramr infer over dataset_type={dataset_type!r} writes each input's contrast "
            "into its manifest, and the arm declares none: set data.pairing.contrasts."
        )
    paths = _inputs(dataset_type, route, input_paths)
    named = list(volumes) if volumes is not None else [None] * len(paths)
    root = Path(os.path.commonpath([p.parent for p in paths]))
    rows = [
        {
            "path": p.relative_to(root).as_posix(),
            "contrast": _column_contrast(config, p, declared, route.named_contrast),
            **route.identity(p),
            **({} if volume is None else {"volume": volume}),
        }
        for p, volume in zip(paths, named, strict=True)
    ]
    written = write_v1("manifest_from_files", root, route.profile, rows, out)
    return InferenceIndex(written, paths, named, route.read_as)


def _column_contrast(config: Any, path: Path, declared: list[str], named: bool) -> str:
    if named:
        return contrast_of(path, declared)
    contrast = getattr(config.data, "input_contrast", None)
    return contrast.name if contrast is not None else "image"


def source_affine(path: str | Path) -> np.ndarray | None:
    """The affine an output should carry for this input, or ``None`` when the file has none.

    A NIfTI input carries its own. An h5 input carries one only under an ``affine`` dataset; the h5
    readers otherwise substitute identity, which would be a fabricated geometry.
    """
    src = Path(path)
    if is_nifti_path(src):
        return shape_and_affine(src)[1]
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
    "Route",
    "contrast_of",
    "route_for",
    "source_affine",
    "write_inference_manifest",
]
