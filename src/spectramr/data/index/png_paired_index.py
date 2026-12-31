"""The paired-PNG index: LR/HR directories matched by stem."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

__all__ = ["build_png_paired_index", "find_common_png_stems", "list_png_files"]


def list_png_files(directory: Path) -> list[Path]:
    """Return all PNG files in ``directory`` sorted lexicographically."""

    return sorted(directory.glob("*.png"))


def find_common_png_stems(directories: Iterable[Path]) -> list[str]:
    """Return file stems that are present across every provided directory."""

    stem_sets = []
    for directory in directories:
        stems = {path.name for path in list_png_files(directory)}
        stem_sets.append(stems)

    if not stem_sets:
        return []

    common = set.intersection(*stem_sets)
    return sorted(common)


def _find_dir(root: Path, name: str) -> Path | None:
    direct = root / name
    if direct.is_dir():
        return direct
    for d in sorted(root.rglob(name)):
        if d.is_dir():
            return d
    return None


def build_png_paired_index(
    data_root: str | Path,
    lr_dir: str = "A_LRSI",
    hr_dir: str = "A_HRSI",
    lesion_dir: str | None = None,
) -> list[dict[str, str | None]]:
    """Pair LR ↔ HR PNGs by common filename.

    Returns records ``{'input': <LR path>, 'target': <HR path>,
    'lesion': <path|None>, 'stem': <filename>}``. A filename present in only one
    of LR/HR is excluded. Raises if ``data_root`` is missing or either field
    directory cannot be located beneath it.
    """
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"PNG-paired data_root does not exist: {root}")
    lr = _find_dir(root, lr_dir)
    hr = _find_dir(root, hr_dir)
    if lr is None or hr is None:
        raise ValueError(
            f"Could not locate both PNG directories under {root}: "
            f"lr '{lr_dir}'={'found' if lr else 'MISSING'}, "
            f"hr '{hr_dir}'={'found' if hr else 'MISSING'}."
        )
    lesion = _find_dir(root, lesion_dir) if lesion_dir else None
    lesion_names = {p.name for p in list_png_files(lesion)} if lesion else set()

    records: list[dict[str, str | None]] = []
    for name in find_common_png_stems([lr, hr]):
        lesion_path = str(lesion / name) if (lesion is not None and name in lesion_names) else None
        records.append(
            {
                "input": str(lr / name),
                "target": str(hr / name),
                "lesion": lesion_path,
                "stem": name,
                "file_id": name,  # the split guard digests records by file_id
            }
        )
    return records
