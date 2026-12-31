"""The nets of arteries that ``vessel_physics.branching`` puts into the slab of an anatomy, and the names of
their parts. ``spectramr_io.vessel_anatomy`` owns the arteries."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from functools import lru_cache
from typing import Any, NamedTuple

from spectramr.config.schemas.data.scanner_twin_chest_nets import (
    AORTA,
    LUNGS,
    chest_cell_mm,
    chest_nets,
)
from spectramr.config.schemas.data.scanner_twin_grid import pair
from spectramr.core.native_extension import extension_submodule

__all__ = [
    "CELLS_PER_PIXEL",
    "NETS_OF",
    "anatomy_library",
    "cells_mm",
    "mean_nets",
    "named_parts",
    "net_part",
    "net_parts",
]

#: Cells of the tissue maps along a pixel: what ``patient_volume.render_volume`` draws.
CELLS_PER_PIXEL = 2


def anatomy_library() -> Any:
    names = ("coarsest_mm", "aortic_net", "carotid_net", "willis_net")
    user = f"data.scanner_twin: vessel_physics.branching needs vessel_anatomy.{', '.join(names)}"
    return extension_submodule(user, "vessel_anatomy", names)


def _willis(seed: int | None) -> dict[str, Any]:
    return {"circle_of_willis": anatomy_library().willis_net((64.0, 80.0, 60.0), seed)}


def _abdomen(seed: int | None) -> dict[str, Any]:
    return {"aorta": anatomy_library().aortic_net(seed=seed)}


def _neck(seed: int | None) -> dict[str, Any]:
    net = anatomy_library().carotid_net((0.0, 0.0, 0.0), seed)
    return {"carotid_left": net, "carotid_right": net}


class _NetRow(NamedTuple):
    #: The library's nets. Each has the speeds of one vessel, named as it is.
    nets: tuple[str, ...]
    #: The vessels that flow in the slab with them.
    vessels: tuple[str, ...]
    #: What a message, and ``vessel_anatomy.coarsest_mm``, call the nets.
    kind: str
    #: The nets by name: with the published means, or as a seed draws a patient.
    build: Callable[[int | None], dict[str, Any]]
    #: Whether they differ between the sexes.
    sexed: bool = False
    #: Whether the output of the heart sets their speeds, not ``speeds``.
    by_output: bool = False
    #: The nets that ``vessel_physics`` asks for; None: all.
    chosen: Callable[[Any], tuple[str, ...]] | None = None
    #: The largest cell that holds the nets of ``vessel_physics`` narrowed by jets; None: ``coarsest_mm``.
    cell: Callable[[Any, tuple[Any, ...]], float] | None = None

    def here(self, physics: Any) -> tuple[str, ...]:
        """The nets that ``physics`` puts into a slab."""
        if not physics.branching:
            return ()
        return self.chosen(physics) if self.chosen else self.nets

    def cell_mm(self, physics: Any, jets: tuple[Any, ...]) -> float:
        """The largest cell that holds the nets for every seed."""
        if self.cell is not None:
            return self.cell(physics, jets)
        return float(anatomy_library().coarsest_mm(self.kind, jets=jets))


NETS_OF: dict[str, _NetRow] = {
    "brain": _NetRow(
        ("circle_of_willis",), ("sagittal_sinus", "circle_of_willis"), "circle_of_willis", _willis
    ),
    "abdomen": _NetRow(("aorta",), ("aorta", "vena_cava"), "aorta", _abdomen, sexed=True),
    "neck": _NetRow(
        ("carotid_left", "carotid_right"), ("carotid_left", "carotid_right"), "carotid", _neck, sexed=True
    ),
    "thorax": _NetRow(
        (AORTA, LUNGS), (AORTA, LUNGS), "thorax", chest_nets, sexed=True, by_output=True,
        chosen=lambda physics: physics.chest.nets, cell=chest_cell_mm,
    ),
}  # fmt: skip


@lru_cache(maxsize=64)
def mean_nets(anatomy: str, seed: int | None = None) -> dict[str, Any]:
    """The library's net of each name: with the published means, or as ``seed`` draws a patient."""
    return NETS_OF[anatomy].build(seed)


def named_parts(nets: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """``{name in a configuration: (net, part)}``: a part goes by its own name, or by ``<net>.<part>``
    where two of ``nets`` have it."""
    rows = [(net, part) for net, one in nets.items() for part in one.parts]
    count = Counter(part for _, part in rows)
    return {part if count[part] == 1 else f"{net}.{part}": (net, part) for net, part in rows}


@lru_cache(maxsize=4)
def _parts(anatomy: str) -> dict[str, tuple[str, str]]:
    return named_parts(mean_nets(anatomy))


def net_part(anatomy: str, name: str) -> tuple[str, str]:
    """The net and the part that ``name`` means; an unknown one is of the net before its dot, or the first."""
    net, _, part = name.rpartition(".")
    return _parts(anatomy).get(name, (net or NETS_OF[anatomy].nets[0], part))


def net_parts(anatomy: str) -> tuple[str, ...]:
    """The parts of the nets of ``anatomy`` that every patient has, any of which a stenosis may narrow."""
    return tuple(n for n in _parts(anatomy) if not n.startswith("communicating"))


def cell_mm(config: Any, anatomy: str) -> float:
    """The longest side in the plane of a cell of the simulation."""
    sides = zip(pair(config.fov_mm[anatomy]), pair(config.matrix), strict=True)
    return max(fov / (n * CELLS_PER_PIXEL) for fov, n in sides)


def cells_mm(config: Any, slab: Any, anatomy: str) -> tuple[float, float]:
    """:func:`cell_mm`, and the thickness of the layers of the simulation."""
    return cell_mm(config, anatomy), slab.slice_mm / getattr(slab, "layers_per_partition", 1)
