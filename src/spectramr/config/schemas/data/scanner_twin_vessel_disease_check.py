"""What the blocks of ``scanner_twin_vessel_disease`` need of the nets and vessels of a slab, refused at
load by the YAML path."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from spectramr.config.schemas.data.scanner_twin_chest_nets import PATIENTS
from spectramr.config.schemas.data.scanner_twin_vessel_nets import (
    NETS_OF,
    cells_mm,
    mean_nets,
    net_part,
    net_parts,
)
from spectramr.core.native_extension import extension_submodule

__all__ = ["check_vessel_disease"]


@lru_cache(maxsize=32)
def _least_neck_mm(
    where: str, anatomy: str, name: str, at: Any, direction: Any, dome: Any, neck: Any
) -> float:
    """The width of the narrowest neck that the library gives the aneurysm, on the mean net of ``anatomy`` and
    on those of some patients, whose arteries are shorter or thinner; what does not fit one is refused."""
    library = extension_submodule(where, "vessel_disease", ("with_aneurysm",))
    net, part = net_part(anatomy, name)
    how = {"at_mm": at, "direction": direction, "dome_mm": dome, "neck_mm": neck}
    try:
        ill = [
            library.with_aneurysm(mean_nets(anatomy, seed)[net], part, seed=seed, **how)
            for seed in (None, *range(PATIENTS))
        ]
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from exc
    return min(2.0 * one.parts[f"{part}_neck"].radius_mm for one in ill)


def _check_aneurysm(config: Any, row: Any, slab: Any, anatomies: list[str], where: str) -> None:
    one = row.vessel_physics.aneurysm
    if anatomies != ["brain"] and None in (one.at_mm, one.neck_mm, one.dome_mm):
        raise ValueError(
            f"{where}: the published places and sizes are of a brain: state at_mm, direction, dome_mm and neck_mm"
        )
    library = extension_submodule(where, "vessel_net", ("largest_cell_mm",))
    for anatomy in anatomies:
        ends = zip(one.dome_mm or (None,) * 2, one.neck_mm or (None,) * 2, strict=True)
        least = min(
            _least_neck_mm(where, anatomy, one.part, one.at_mm, one.direction, *sizes)
            for sizes in ends
        )
        most = float(library.largest_cell_mm([least]))
        if max(cells_mm(config, slab, anatomy)) > most:
            raise ValueError(
                f"{where}: a neck of {least:.3g} mm needs cells and layers of at most {most:.3g} mm: raise "
                "scanner_twin.matrix or layers_per_partition, or neck_mm"
            )


def _check_separation(row: Any, anatomies: list[str], where: str) -> None:
    one = row.vessel_physics.separation
    for anatomy in anatomies:
        (net, part), (other, parent) = (net_part(anatomy, n) for n in (one.part, one.parent))
        joined = {b for a, _, b, _ in mean_nets(anatomy)[net].joins() if a == part}
        if other != net or parent not in joined:
            raise ValueError(f"{where}: {one.part!r} does not leave {one.parent!r}")


def check_vessel_disease(
    config: Any,
    row: Any,
    slab: Any,
    anatomies: list[str],
    of: dict[str, tuple[str, ...]],
    where: str,
) -> None:
    """``of`` are the vessels that flow in the slab of each anatomy."""
    physics = row.vessel_physics
    named = {
        "aneurysm": physics.aneurysm and (physics.aneurysm.part,),
        "separation": physics.separation and (physics.separation.part, physics.separation.parent),
        "plaque": physics.plaque and (row.jet.vessel if row.jet else None,),
    }
    for name, parts in named.items():
        if parts is None:
            continue
        if not physics.branching:
            raise ValueError(f"{where}.{name} is of a net of arteries: state branching")
        if parts == (None,):
            raise ValueError(f"{where}.plaque narrows the artery at the stenosis: state jet")
        for anatomy in anatomies:
            if unknown := [p for p in parts if p not in net_parts(anatomy)]:
                raise ValueError(
                    f"{where}.{name}: {unknown} are not parts of the net of {anatomy}: {list(net_parts(anatomy))}"
                )
    if physics.aneurysm is not None:
        _check_aneurysm(config, row, slab, anatomies, f"{where}.aneurysm")
    if physics.separation is not None:
        _check_separation(row, anatomies, f"{where}.separation")
    if physics.swirl is None:
        return
    for anatomy in anatomies:
        nets = NETS_OF[anatomy].nets if physics.branching else ()
        if physics.swirl.vessel not in (tubes := [n for n in of[anatomy] if n not in nets]):
            raise ValueError(
                f"{where}.swirl.vessel: {physics.swirl.vessel!r} is not a vessel without branches of "
                f"{anatomy}: {tubes}"
            )
