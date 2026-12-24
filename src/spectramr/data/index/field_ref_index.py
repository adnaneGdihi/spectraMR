"""The field-reference index: each anatomy NIfTI with its optional B0/B1 maps."""

from __future__ import annotations

from pathlib import Path

__all__ = ["build_field_ref_index"]


def _resolve(root: Path, p: str) -> Path:
    pp = Path(p)
    return pp if pp.is_absolute() else root / pp


def build_field_ref_index(
    data_root: str | Path,
    anatomy_glob: str,
    b0_map: str | None = None,
    b1_map: str | None = None,
) -> list[dict[str, str | None]]:
    """Pair each anatomy NIfTI (``anatomy_glob`` under ``data_root``) with the
    shared field map(s).

    Returns records ``{'target', 'path', 'b0_map', 'b1_map'}``. Raises if ``data_root`` is
    missing, neither field map is given, a named field map is absent, or the glob
    matches no anatomy.
    """
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"field_ref data_root does not exist: {root}")
    if b0_map is None and b1_map is None:
        raise ValueError(
            "field_ref requires at least one of b0_map / b1_map (the real field "
            "the run grades against)."
        )
    b0 = _resolve(root, b0_map) if b0_map else None
    b1 = _resolve(root, b1_map) if b1_map else None
    for name, pth in (("b0_map", b0), ("b1_map", b1)):
        if pth is not None and not pth.is_file():
            raise FileNotFoundError(f"field_ref {name} not found: {pth}")

    anatomy = sorted(root.glob(anatomy_glob))
    if not anatomy:
        raise FileNotFoundError(f"field_ref found no anatomy under {root}/{anatomy_glob}")
    return [
        {
            "target": str(a),
            "path": str(a),  # the split key's file field
            "b0_map": str(b0) if b0 else None,
            "b1_map": str(b1) if b1 else None,
        }
        for a in anatomy
    ]
