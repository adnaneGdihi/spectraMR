"""What a preprocessing output directory holds: the per-artifact file lists, the subject id a
filename pairs on, and the sample record the index is made of."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from spectramr.data.plane_spec.preprocessed_task import TaskType


@dataclass(frozen=True)
class PreprocessedSample:
    """Type-safe sample descriptor from preprocessing outputs.

    Immutable dataclass per Directive 3.0 (Immutable State by Default).
    """

    subject_id: str
    input_path: Path
    target_path: Path
    coil_sensitivity_path: Path | None = None
    statistics_path: Path | None = None
    task_type: TaskType = TaskType.RECONSTRUCTION


@dataclass(frozen=True)
class ArtifactDiscovery:
    """Result of scanning preprocessing output directory."""

    kspace: list[Path]
    coil_sensitivity: list[Path]
    nifti_reconstructed: list[Path]
    normalized: list[Path]
    registered: list[Path]
    statistics: list[Path]

    def available_artifacts(self) -> list[str]:
        """Return list of artifact types that have files."""
        result = []
        for field_name in [
            "kspace",
            "coil_sensitivity",
            "nifti_reconstructed",
            "normalized",
            "registered",
            "statistics",
        ]:
            if getattr(self, field_name):
                result.append(field_name)
        return result


def discover_artifacts(output_dir: Path) -> ArtifactDiscovery:
    """Scan output directory for available preprocessing artifacts.

    Returns:
        ArtifactDiscovery with lists of files per artifact type
    """

    def list_files(
        subdir: str, patterns: Sequence[str] = ("*.npy", "*.pt", "*.nii.gz", "*.h5")
    ) -> list[Path]:
        subdir_path = output_dir / subdir
        if not subdir_path.exists():
            return []
        files = []
        for pattern in patterns:
            files.extend(subdir_path.glob(pattern))
        return sorted(files)

    return ArtifactDiscovery(
        kspace=list_files("kspace", ("*.pt", "*.h5")),
        coil_sensitivity=list_files("coil_sensitivity", ("*.pt",)),
        nifti_reconstructed=list_files("nifti_reconstructed", ("*.nii.gz", "*.nii")),
        normalized=list_files("normalized", ("*.nii.gz", "*.nii")),
        registered=list_files("registered", ("*.nii.gz", "*.nii", "*.h5")),
        statistics=list_files("statistics", ("*.json",)),
    )


def extract_subject_id(path: Path) -> str:
    """Extract subject ID from file path.

    Removes common suffixes to match files across artifact types.
    """
    name = path.stem
    # Handle double extension (.nii.gz)
    if name.endswith(".nii"):
        name = name[:-4]

    # Remove common suffixes
    for suffix in [
        "_rss",
        "_coil_maps",
        "_compressed",
        "_stats",
        "_reconstructed",
        "_normalized",
        "_registered",
        # Common contrast suffixes for simple generic pairing
        "_T1w",
        "_t1w",
        "_T1",
        "_t1",
        "_T2w",
        "_t2w",
        "_T2",
        "_t2",
        "_FLAIR",
        "_flair",
        "_PD",
        "_pd",
    ]:
        if name.endswith(suffix):
            name = name[: -len(suffix)]

    return name
