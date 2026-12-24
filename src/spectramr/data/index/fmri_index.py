"""The fMRI index: one record per 4-D BOLD volume."""

from __future__ import annotations

from pathlib import Path

__all__ = ["build_fmri_index"]


def build_fmri_index(
    data_root: str | Path, glob_pattern: str = "**/*.nii*"
) -> list[dict[str, str]]:
    """Index 4-D BOLD volumes under ``data_root``.

    One record per volume. Kept separate from :class:`FMRIVolumeDataset`'s own
    directory scan so the pipeline route can split train/val the way every other
    registered dataset does, rather than re-scanning the tree twice.
    """
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"fMRI data_root does not exist: {root}")
    files = sorted(root.glob(glob_pattern))
    if not files:
        raise ValueError(
            f"No 4-D BOLD volumes matched {glob_pattern!r} under {root}. "
            "dataset_type='fmri' requires NIfTI/NumPy volumes with a trailing "
            "time axis."
        )
    # "path" is what the split key reads (splits.split_utils.FILE_KEYS).
    return [{"volume": str(f), "path": str(f)} for f in files]
