"""The oracle bSSFP index: each stack with its B0 map."""

from __future__ import annotations

from pathlib import Path

__all__ = ["build_oracle_bssfp_index"]


def _resolve(root: Path, p: str) -> Path:
    pp = Path(p)
    return pp if pp.is_absolute() else root / pp


def build_oracle_bssfp_index(
    data_root: str | Path,
    stack_glob: str,
    b0_map: str,
) -> list[dict[str, str]]:
    """Pair each phase-cycled-stack NIfTI (``stack_glob``) with the shared B0 map.

    Returns records ``{'stack', 'path', 'b0_map'}``. Raises if ``data_root`` is missing,
    the B0 map is absent, or the glob matches no stack (no silent fallback — the
    field reference must exist for the run to be falsifiable).
    """
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"oracle_bssfp data_root does not exist: {root}")
    b0 = _resolve(root, b0_map)
    if not b0.is_file():
        raise FileNotFoundError(f"oracle_bssfp b0_map not found: {b0}")
    stacks = sorted(root.glob(stack_glob))
    if not stacks:
        raise FileNotFoundError(
            f"oracle_bssfp found no phase-cycled stacks under {root}/{stack_glob} "
            "(extract the TWIX bSSFP to a real-interleaved [H,W,2N] NIfTI first)."
        )
    # "path" is what the split key reads; the B0 map is shared, so it identifies nothing.
    return [{"stack": str(s), "path": str(s), "b0_map": str(b0)} for s in stacks]
