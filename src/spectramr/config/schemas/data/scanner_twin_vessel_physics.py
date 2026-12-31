"""``vessel_physics`` of the blood of a slab: vessels that branch, walls that move, turbulence.
SIMULATED; ``spectramr_io`` names the papers its values come from.

``phase_contrast`` and ``blood_flow.vessels`` hold the same block, and :func:`check_vessel_physics`
refuses by name what the two kinds of scan have no model of.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from spectramr.config.schemas.data.scanner_twin_great_vessels import (
    DEFAULTS,
    GreatVesselsSchema,
    check_great_vessels,
)
from spectramr.config.schemas.data.scanner_twin_options import LATE
from spectramr.config.schemas.data.scanner_twin_vessel_disease import (
    ScannerTwinAneurysmSchema,
    ScannerTwinPlaqueSchema,
    ScannerTwinSeparationSchema,
    ScannerTwinSwirlSchema,
)
from spectramr.config.schemas.data.scanner_twin_vessel_disease_check import check_vessel_disease
from spectramr.config.schemas.data.scanner_twin_vessel_nets import (
    CELLS_PER_PIXEL,
    NETS_OF,
    cells_mm,
    net_part,
    net_parts,
)

__all__ = [
    "MOST_STRAIN",
    "ScannerTwinVesselPhysicsSchema",
    "check_net_anatomies",
    "check_vessel_physics",
    "loses_blood",
    "moving_walls",
    "narrowed_vessels",
    "nets_here",
    "slab_vessels",
]

#: The largest strain of a wall that may be stated.
MOST_STRAIN = 0.3


class ScannerTwinVesselPhysicsSchema(BaseModel):
    """What the vessels of a slab do beyond carrying a steady profile through a fixed tube."""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    branching: bool = Field(
        False,
        description="Vessels that branch and join: the circle of Willis in a brain, the coeliac, "
        "mesenteric, renal and iliac arteries in an abdomen, the forks of the carotid arteries in a neck, the "
        "aorta with its arch or the arteries of the lungs in a thorax, "
        "with the calibres of each patient.",
        json_schema_extra=LATE,
    )
    turbulence: bool = Field(
        False,
        description="Velocities that spread behind the stenosis, which costs signal there.",
        json_schema_extra=LATE,
    )
    walls: bool | dict[str, float] = Field(
        False,
        description="Arteries that widen with every beat: true draws the strain of each patient around "
        "the published means; a map gives the strain of the diameter of named vessels.",
        json_schema_extra=LATE,
    )

    sex: Literal["male", "female", "drawn"] | None = Field(
        None,
        description="With branching in an abdomen or a thorax: whose iliac, coeliac and mesenteric arteries, wider in men (iliac "
        "11.9 mm against 10.3 mm on average); drawn takes one or the other for each patient. Unset: men. Nothing else of the patient follows it.",
        json_schema_extra=LATE,
    )

    fork_mm: tuple[float, float] = Field(
        (0.0, 0.0),
        description="With branching in a neck: range of the height of the forks from the middle slice.",
        json_schema_extra=LATE,
    )
    aneurysm: ScannerTwinAneurysmSchema | None = Field(
        None, description="A sac on an artery of the net; unset: none.", json_schema_extra=LATE
    )
    plaque: ScannerTwinPlaqueSchema | None = Field(
        None,
        description="Tissue that fills what jet takes from the lumen; unset: that of the neighbours.",
        json_schema_extra=LATE,
    )
    separation: ScannerTwinSeparationSchema | None = Field(
        None, description="Slow blood behind a fork of the net; unset: none.", json_schema_extra=LATE
    )
    swirl: ScannerTwinSwirlSchema | None = Field(
        None, description="Blood that turns about its vessel; unset: none.", json_schema_extra=LATE
    )

    great_vessels: GreatVesselsSchema | None = Field(
        None,
        description="With branching in a thorax: which of its arteries flow, their beat and the diseases of the aorta, "
        "that of an abdomen too; unset: a healthy aorta of 45 years.",
        json_schema_extra=LATE,
    )

    @property
    def chest(self) -> GreatVesselsSchema:
        """``great_vessels``, or what a thorax has without the block."""
        return self.great_vessels or DEFAULTS

    @field_validator("fork_mm")
    @classmethod
    def ordered(cls, value: tuple[float, float]) -> tuple[float, float]:
        if value[0] > value[1]:
            raise ValueError(f"vessel_physics.fork_mm needs low <= high, got {value}")
        return value

    @field_validator("walls")
    @classmethod
    def strains(cls, value: bool | dict[str, float]) -> bool | dict[str, float]:
        if isinstance(value, bool):
            return value
        if not value:
            raise ValueError("vessel_physics.walls names no vessel: write true or false")
        if wrong := {n: v for n, v in value.items() if not 0 <= v <= MOST_STRAIN}:
            raise ValueError(
                f"vessel_physics.walls: a strain lies between 0 and {MOST_STRAIN:g}, got {wrong}"
            )
        return value


def _physics(row: Any) -> ScannerTwinVesselPhysicsSchema:
    return getattr(row, "vessel_physics", None) or ScannerTwinVesselPhysicsSchema()


def moving_walls(row: Any) -> bool:
    """Whether the lumen of ``row``, the block with the vessels of a slab, differs between heart phases:
    its masks then have a phase axis (``core.flow_masks``)."""
    return bool(_physics(row).walls)


def slab_vessels(row: Any, of: dict[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
    """The vessels of each anatomy whose speeds ``row`` may state: those ``of`` it, or with a net."""
    if not _physics(row).branching:
        return of
    out = dict(of)
    for anatomy in set(of) & set(NETS_OF):
        nets, vessels, *_ = NETS_OF[anatomy]
        here = nets_here(row, anatomy)
        out[anatomy] = tuple(v for v in vessels if v in here or v not in nets)
    return out


def nets_here(row: Any, anatomy: str) -> tuple[str, ...]:
    """The nets in the slab of ``anatomy`` that ``row`` asks for."""
    return NETS_OF[anatomy].here(_physics(row)) if anatomy in NETS_OF else ()


def narrowed_vessels(row: Any, of: dict[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
    """The vessels of each anatomy that a stenosis of ``row`` may narrow; of a net, its parts."""
    if not _physics(row).branching:
        return of
    out = dict(of)
    for anatomy, (nets, names, *_) in NETS_OF.items():
        if anatomy in of:
            out[anatomy] = (*net_parts(anatomy), *(n for n in names if n not in nets))
    return out


def loses_blood(row: Any, anatomy: str, vessel: str) -> str | None:
    """Why the flow through two planes of ``vessel`` differs even in the truth; None where it does not."""
    physics = _physics(row)
    if getattr(row, "csf", None) is not None:
        return "the volume of CSF that moves falls with the height"
    if getattr(row, "flow_field", None) is not None:
        return "the flow of a file may branch, or lose volume"
    if (
        physics.branching
        and anatomy in NETS_OF
        and vessel in (*NETS_OF[anatomy].nets, *net_parts(anatomy))
    ):
        return "branches between two planes take blood away"
    if physics.walls:
        from spectramr.core.native_extension import extension_submodule

        user = "data.scanner_twin: vessel_physics.walls"
        library = extension_submodule(user, "vessel_wall", ("Walls",))
        given = {} if physics.walls is True else dict(physics.walls)
        if library.Walls(given).strains().get(vessel, 0.0) > 0:
            return "its walls take blood up as they widen"
    return None


def _coarsest_mm(row: Any, anatomy: str) -> float:
    """The largest cell that holds the net of ``anatomy`` for every seed, at the largest narrowing."""
    from spectramr.core.native_extension import extension_submodule

    jets: tuple[Any, ...] = ()
    if row.jet is not None and row.jet.vessel in net_parts(anatomy):
        flow = extension_submodule("data.scanner_twin: jet", "vessel_flow", ("Jet",))
        jets = (flow.Jet(net_part(anatomy, row.jet.vessel)[1], row.jet.narrowing[1]),)
    return NETS_OF[anatomy].cell_mm(_physics(row), jets)


def _check_net(config: Any, row: Any, slab: Any, anatomies: list[str], where: str) -> None:
    """Every net fits cells of this size, for every seed: refused at load, not at the patient whose
    arteries happen to be thin."""
    for anatomy in anatomies:
        most = _coarsest_mm(row, anatomy)
        cell, layer = cells_mm(config, slab, anatomy)
        if max(cell, layer) > most:
            raise ValueError(
                f"{where}.branching: the arteries of the net {NETS_OF[anatomy].kind} need cells and layers "
                f"of at most {most:g} mm for every patient; fov_mm over {CELLS_PER_PIXEL} matrix gives "
                f"{cell:.3g} mm, and slice_mm over layers_per_partition {layer:.3g} mm"
            )


def check_net_anatomies(row: Any, anatomies: list[str], where: str) -> None:
    """Refuse ``branching`` for an anatomy without a net, before its vessels are asked for."""
    if _physics(row).branching and (other := [a for a in anatomies if a not in NETS_OF]):
        raise ValueError(
            f"{where}.vessel_physics.branching: there is no net for {other}; use {sorted(NETS_OF)}"
        )


def check_vessel_physics(
    config: Any,
    row: Any,
    slab: Any,
    anatomies: list[str],
    of: dict[str, tuple[str, ...]],
    where: str,
) -> None:
    """Refuse at load, by the YAML path ``where``, what the vessels of ``row`` in ``slab`` cannot do.
    ``of`` are the vessels of each anatomy."""
    physics, where = _physics(row), f"{where}.vessel_physics"
    if physics.turbulence and row.jet is None:
        raise ValueError(f"{where}.turbulence begins behind a stenosis: state jet")
    if physics.sex and not any(NETS_OF[a].sexed for a in anatomies if nets_here(row, a)):
        raise ValueError(
            f"{where}.sex: it sets the arteries of the net of an abdomen, a neck or a thorax alone: state "
            "branching and such a patient"
        )
    if physics.fork_mm != (0.0, 0.0) and not (physics.branching and "neck" in anatomies):
        raise ValueError(f"{where}.fork_mm is of the net of a neck: state branching and such a patient")
    if physics.walls and getattr(row, "heart_phases", 1) == 1:
        raise ValueError(
            f"{where}.walls: they move over the beat, which only item: phase_contrast with "
            "heart_phases above 1 scans"
        )
    if isinstance(physics.walls, dict):
        here = {name for a in anatomies for name in of[a]}
        if other := sorted(set(physics.walls) - here):
            raise ValueError(f"{where}.walls: {other} are not among the vessels {sorted(here)}")
    stated = row.model_copy(update={"vessel_physics": physics})
    check_great_vessels(stated, slab, anatomies, where)
    if physics.branching:
        _check_net(config, row, slab, anatomies, where)
    check_vessel_disease(config, stated, slab, anatomies, of, where)
