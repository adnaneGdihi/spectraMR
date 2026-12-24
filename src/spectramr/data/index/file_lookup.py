"""Where a record's files are and what their names say."""

from __future__ import annotations

import fnmatch
import re
from pathlib import Path

_ECHO_RE = re.compile(r"echo[-_]?(\d+)", re.IGNORECASE)


def parse_echo_index_from_filename(path: str | Path) -> int | None:
    """Extract the echo index (1-based) from a BIDS-style filename.

    Examples:

    - ``sub-001_echo-1_T2w.nii.gz`` → 1
    - ``sub-001_echo-12_PD.nii.gz`` → 12
    - ``sub-001_T2w.nii.gz`` → None
    """
    name = Path(path).name
    match = _ECHO_RE.search(name)
    if match is None:
        return None
    return int(match.group(1))


_SIDECAR_SUFFIXES: tuple[str, ...] = (
    "_brain_mask.nii.gz",
    "_brain_mask.nii",
    "_brainmask.nii.gz",
    "_brainmask.nii",
    "_mask.nii.gz",
    "_mask.nii",
)


def _strip_nifti_suffix(path: Path) -> str:
    name = path.name
    for suffix in (".nii.gz", ".nii"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def _find_sidecar_mask(volume_path: Path) -> Path | None:
    stem = _strip_nifti_suffix(volume_path)
    parent = volume_path.parent
    for suffix in _SIDECAR_SUFFIXES:
        candidate = parent / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


def _sibling_target(volume: Path, suffix: str) -> Path | None:
    """The companion target beside ``volume``, or None if absent.

    ``sub-01_bold.nii.gz`` + ``_target`` -> ``sub-01_bold_target.nii.gz``.
    Handles the double extension NIfTI uses.
    """
    name = volume.name
    for ext in (".nii.gz", ".nii", ".npy"):
        if name.endswith(ext):
            candidate = volume.with_name(f"{name[: -len(ext)]}{suffix}{ext}")
            return candidate if candidate.exists() else None
    return None


def _list_volumes(root: Path, exts=(".nii", ".nii.gz", ".npy")) -> list[Path]:
    if not root.exists():
        return []
    out: list[Path] = []
    for ext in exts:
        out.extend(sorted(root.glob(f"**/*{ext}")))
    return out


_SUFFIXES = (".mrd", ".h5")


def resolve_nominal_file(measured_path: str | Path, nominal_glob: str) -> str:
    """Resolve the single nominal-trajectory sibling of ``measured_path``.

    Globs the measured file's directory for ``nominal_glob`` (excluding the
    measured file itself) and requires exactly one match — no silent fallback
    on 0 or >1 (the pairing must be unambiguous for ``Δk_true = measured -
    nominal`` to be well-defined).
    """
    p = Path(measured_path)
    matches = sorted(
        str(c)
        for c in p.parent.glob("*")
        if c.is_file()
        and c.suffix.lower() in _SUFFIXES
        and fnmatch.fnmatch(c.name, nominal_glob)
        and str(c) != str(p)
    )
    if len(matches) != 1:
        raise FileNotFoundError(
            f"resolve_nominal_file: expected exactly one file matching "
            f"{nominal_glob!r} beside {p.name} (excluding it), found "
            f"{len(matches)}: {matches}"
        )
    return matches[0]


def _canonical_depth_index(spatial: tuple[int, ...]) -> int:
    """Index (within ``spatial``) of the slice/depth axis.

    For anisotropic brain volumes the in-plane is a square pair (``H == W``)
    and the slice axis is the odd one out. Given the three spatial sizes in
    stored order, return the index of the axis whose size differs from an
    otherwise-equal pair. When the pattern is ambiguous — isotropic (all
    equal) or all-distinct — return the last index, i.e. assume the volume is
    already canonical ``[..., D]`` and leave it untouched.

    This is provably identity for every correctly-oriented ``[C, H, W, D]``
    volume and only rewrites a genuinely transposed one (e.g. the sub-0011
    T1w stored ``[C, D, H, W]``, manifest shape ``[1, 150, 448, 448]``).
    """
    s = list(spatial)
    if len(s) != 3:
        return len(s) - 1
    a, b, c = s
    if a == b and c != a:
        return 2
    if a == c and b != a:
        return 1
    if b == c and a != b:
        return 0
    return 2  # isotropic or all-distinct → assume already depth-last


def header_depth(shape: tuple[int, ...], slice_axis: int, canonicalize: bool) -> int:
    """Window depth of an on-disk header shape ``(X, Y, Z[, C])``; a 2-D file is one slice.

    The trailing axis of a 4-D file is channels, so only the first three extents are spatial.
    """
    if len(shape) < 3:
        return 1
    spatial = tuple(int(x) for x in shape[:3])
    return spatial[_canonical_depth_index(spatial) if canonicalize else slice_axis]
