"""Which vessels a config may name in its anatomies, for a slice and for a slab."""

from __future__ import annotations

from typing import Any

__all__ = ["check_cerebral_vessels", "check_vessels"]


def check_vessels(
    row: Any, anatomies: list[str], vessels_of: dict[str, tuple[str, ...]], where: str,
    narrowed: dict[str, tuple[str, ...]] | None = None,
) -> None:  # fmt: skip
    """Refuse speeds or a stenosis of a vessel that ``anatomies`` do not have, at the YAML path
    ``where``. ``narrowed`` are the vessels a stenosis may take, if they are others."""
    here = {name for a in anatomies for name in vessels_of[a]}
    if unknown := sorted(set(row.speeds) - here):
        raise ValueError(
            f"{where}.speeds: {unknown} are not vessels of {anatomies}: {sorted(here)}"
        )
    for field in ("reversal_cm_s", "wave"):
        if pumps := [n for n, v in row.speeds.items() if getattr(v, field) and "ventricle" in n]:
            raise ValueError(f"{where}.speeds: {field} is of an artery, not of a chamber: {pumps}")
    vessels_of = narrowed or vessels_of
    if row.jet is not None and (
        without := [a for a in anatomies if row.jet.vessel not in vessels_of[a]]
    ):
        known = {a: list(vessels_of[a]) for a in anatomies}
        raise ValueError(
            f"{where}.jet.vessel: {row.jet.vessel!r} is not in {without}; the vessels are {known}"
        )


def check_cerebral_vessels(row: Any, anatomies: list[str]) -> None:
    where = "scanner_twin.phase_contrast"
    if row.cerebral_vessels == "disc":
        return
    if row.volume is not None or anatomies != ["brain"]:
        raise ValueError(
            f"{where}.cerebral_vessels: path is for patients of a brain in one slice; a slab always "
            "draws the arteries along their way"
        )
    if row.jet and row.jet.peak_cm_s is not None and row.jet.vessel.startswith("middle_cerebral"):
        raise ValueError(
            f"{where}.jet.peak_cm_s: the volume flow sets the speed of a stenosis of an artery that "
            "runs along its path; unset it"
        )
