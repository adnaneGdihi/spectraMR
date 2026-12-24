"""The cine index: one record per 4-D volume, with its sibling target when ``target_suffix`` is set."""

from __future__ import annotations

from pathlib import Path
from typing import Any

__all__ = ["build_cine_index"]


# Volume extensions this module can load, longest-first so the compound
# ``.nii.gz`` wins over ``.gz``. One vocabulary for both the loader and the
# sibling-name rule -- two lists would let ``build_cine_index`` pair a file
# ``_load_4d_volume`` then refuses.
_VOLUME_SUFFIXES: tuple[str, ...] = (".nii.gz", ".nii", ".npy", ".pt")


def _volume_stem(path: Path) -> str:
    """Return the filename with its volume extension removed.

    ``target_suffix`` is substituted for this extension, so the rule has to
    know the whole vocabulary. The previous ``name.replace(".nii.gz", suffix)``
    was a silent no-op on any other format -- and a no-op leaves
    ``target_path == path``, which pairs a volume with **itself**. That was
    unreachable only because ``glob_pattern`` was hardcoded to NIfTI.
    """
    lowered = path.name.lower()
    for suffix in _VOLUME_SUFFIXES:
        if lowered.endswith(suffix):
            return path.name[: -len(suffix)]
    raise ValueError(
        f"Cannot derive a sibling name for {path.name}: it ends with none of "
        f"{list(_VOLUME_SUFFIXES)}. Narrow temporal.glob_pattern, or drop "
        "temporal.target_suffix and self-pair."
    )


def build_cine_index(
    data_root: str | Path,
    glob_pattern: str = "**/*4d.nii.gz",
    target_suffix: str | None = None,
) -> list[dict[str, Any]]:
    """Glob a directory for cine 4D volumes.

    Args:
        data_root: Top-level directory to search.
        glob_pattern: Pattern matching cine inputs. Default matches
            ACDC-style ``*4d.nii.gz`` files.
        target_suffix: If set, every matched input must have a sibling
            named by substituting this for its volume extension
            (e.g. ``"_gt.nii.gz"`` beside an input ``"*_lr.nii.gz"``).

    Returns:
        List of records suitable for :class:`CineMRIDataset`.

    Raises:
        FileNotFoundError: If ``target_suffix`` is set and any matched
            input has no sibling. Reported as one list, not one raise per
            file -- a 100-subject cohort with a typo'd suffix should cost
            one run, not one hundred.
    """
    root = Path(data_root)
    records: list[dict[str, Any]] = []
    missing: list[str] = []
    for path in sorted(root.glob(glob_pattern)):
        if not path.is_file():
            continue
        record: dict[str, Any] = {
            "path": str(path),
            "subject_id": path.parent.name,
            "file_id": path.stem,
        }
        if target_suffix is not None:
            target_path = path.parent / (_volume_stem(path) + target_suffix)
            if target_path.exists():
                record["target_path"] = str(target_path)
            else:
                missing.append(f"{path.name} -> {target_path.name}")
        records.append(record)

    if missing:
        shown = missing[:10]
        more = f" (+{len(missing) - len(shown)} more)" if len(missing) > len(shown) else ""
        raise FileNotFoundError(
            f"target_suffix={target_suffix!r} was requested but "
            f"{len(missing)} of {len(records)} cine inputs under {root} have "
            f"no sibling{more}:\n  " + "\n  ".join(shown) + "\n"
            "Every input needs its pair -- silently dropping the target here "
            "is how an arm reaches the trainer with an input and no target."
        )
    return records
