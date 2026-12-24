"""Artifact discovery and input/target pairing for :class:`PreprocessedIndex`: the files per artifact
directory, the subject id a filename pairs on, and the index of ``PreprocessedSample`` records
with the contrast filters applied (a contrast filter equals a file-name token)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from spectramr.data.index.preprocessed_artifacts import PreprocessedSample
from spectramr.data.plane_spec.preprocessed_task import TaskType

if TYPE_CHECKING:
    from spectramr.data.index.preprocessed_index import PreprocessedIndex

_NAME_TOKEN = re.compile(r"[_\-]")


def names_contrast(path: Path, wanted: Sequence[str] | None) -> bool:
    """Whether a ``_``/``-`` token of the file stem equals a wanted contrast, ignoring case.

    Exact, not substring: ``T1`` must not select ``T1CE`` or ``T1POST``. No filter keeps every file.
    """
    if not wanted:
        return True
    tokens = set(_NAME_TOKEN.split(path.name.split(".")[0].upper()))
    return any(c.upper() in tokens for c in wanted)


def build_preprocessed_index(ds: PreprocessedIndex) -> list[PreprocessedSample]:
    """Build sample index from discovered artifacts.

    Returns:
        List of PreprocessedSample objects

    Raises:
        ValueError: If required artifacts for task are not available
    """
    input_artifact, target_artifact = ds._artifact_names()

    if not input_artifact or not target_artifact:
        # Fallback failed
        raise ValueError(
            f"Could not determine artifacts for task '{ds.task_type}'. "
            "Please specify valid task_type or provide input_artifact/target_artifact."
        )

    # Helper to resolve artifact files: check dataclass first, then filesystem
    def _resolve_files(name: str) -> list[Path]:
        # 1. Check if it's a known artifact in ArtifactDiscovery
        if hasattr(ds.artifacts, name):
            return getattr(ds.artifacts, name)

        # 2. Fallback: Check filesystem for custom directory
        path = ds.output_dir / name
        if path.is_dir():
            # Allow common extensions
            extensions = ["*.nii.gz", "*.nii", "*.h5", "*.pt", "*.npy"]
            files = []
            for ext in extensions:
                files.extend(path.glob(ext))
            return sorted(set(files))  # Unique & sorted

        return []

    input_files = _resolve_files(input_artifact)
    target_files = _resolve_files(target_artifact)

    if not input_files:
        raise ValueError(
            f"No input files found for task '{ds.task_type.value}'. "
            f"Expected files in: {ds.output_dir / input_artifact}"
        )

    if not target_files:
        raise ValueError(
            f"No target files found for task '{ds.task_type.value}'. "
            f"Expected files in: {ds.output_dir / target_artifact}"
        )

    input_by_id: dict[str, Path] = {
        ds._extract_subject_id(f): f for f in input_files if names_contrast(f, ds.contrasts)
    }
    target_by_id: dict[str, Path] = {
        ds._extract_subject_id(f): f
        for f in target_files
        if names_contrast(f, ds.target_contrasts)
    }

    # Coil sensitivity mapping (optional)
    coil_by_id: dict[str, Path] = {}
    if ds.load_coil_sensitivity and ds.artifacts.coil_sensitivity:
        for f in ds.artifacts.coil_sensitivity:
            subject_id = ds._extract_subject_id(f)
            coil_by_id[subject_id] = f

    # Statistics mapping (optional)
    stats_by_id: dict[str, Path] = {}
    if ds.load_statistics and ds.artifacts.statistics:
        for f in ds.artifacts.statistics:
            subject_id = ds._extract_subject_id(f)
            stats_by_id[subject_id] = f

    # Find common subject IDs
    if ds.task_type == TaskType.DENOISING:
        # Self-supervised: input == target
        common_ids = set(input_by_id.keys())
    else:
        common_ids = set(input_by_id.keys()) & set(target_by_id.keys())

    if not common_ids:
        if ds.contrasts:
            raise ValueError(
                f"No matching samples found after filtering. "
                f"Filters: contrasts={ds.contrasts}. "
                f"Input files matched: {len(input_by_id)}"
            )
        raise ValueError(
            f"No matching samples found between input ({len(input_by_id)}) "
            f"and target ({len(target_by_id)}) files."
        )

    # Build samples
    samples = []
    for subject_id in sorted(common_ids):
        samples.append(
            PreprocessedSample(
                subject_id=subject_id,
                input_path=input_by_id[subject_id],
                target_path=target_by_id.get(subject_id, input_by_id[subject_id]),
                coil_sensitivity_path=coil_by_id.get(subject_id),
                statistics_path=stats_by_id.get(subject_id),
                task_type=ds.task_type,
            )
        )

    return samples
