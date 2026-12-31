"""``vessel_physics.great_vessels``: the aorta or the arteries of the lungs of a thorax, and the diseases of an
aorta. SIMULATED; ``spectramr_io.aorta_anatomy`` and ``aorta_disease`` own the calibres, the beat and the sizes."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from spectramr.config.schemas.data.scanner_twin_chest_nets import AORTA, LUNGS, reach_of
from spectramr.config.schemas.data.scanner_twin_vessel_nets import NETS_OF, mean_nets, net_part
from spectramr.config.schemas.data.scanner_twin_volume import slab_ends_mm
from spectramr.core.native_extension import extension_submodule

__all__ = [
    "DEFAULTS",
    "AortaDiseaseSchema",
    "GreatVesselsSchema",
    "check_great_vessels",
]

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)
Range = tuple[float, float]
#: The anatomy with the aorta that a disease needs; a thorax where it is not named.
_HOST = {"abdominal_aneurysm": "abdomen"}


def _ordered(name: str, value: Range) -> Range:
    if value[0] > value[1]:
        raise ValueError(f"great_vessels.{name} needs low <= high, got {value}")
    return value


class AortaDiseaseSchema(BaseModel):
    """A disease of ``spectramr_io.aorta_disease``."""

    model_config = _FROZEN

    name: Literal[
        "ascending_aneurysm", "abdominal_aneurysm", "dissection_a", "dissection_b", "coarctation",
        "valve_stenosis", "bicuspid_valve",
    ] = Field(description="abdominal_aneurysm is of an abdomen, the others of a thorax.")  # fmt: skip
    severity: Range = Field(
        (0.2, 1.0), description="Range of how far it has gone, 0 to 1, per patient."
    )
    share: float = Field(1.0, gt=0, le=1, description="Share of the patients that have it.")

    @field_validator("severity")
    @classmethod
    def ordered(cls, value: Range) -> Range:
        if value[0] < 0 or value[1] > 1:
            raise ValueError(f"great_vessels.disease.severity lies between 0 and 1, got {value}")
        return _ordered("disease.severity", value)


class GreatVesselsSchema(BaseModel):
    """The nets of a thorax and their beat, each range drawn per patient."""

    model_config = _FROZEN

    tree: Literal["thoracic_aorta", "pulmonary_arteries", "both"] = Field(
        "thoracic_aorta",
        description="The net of a thorax that flows; the blood of the other one rests.",
    )
    age_years: Range = Field(
        (45.0, 45.0), description="Range of the age, 18 to 90, that sets calibres and pulse wave."
    )
    output_l_min: Range = Field(
        (5.6, 5.6), description="Range of the cardiac output; women had 4.2 to 4.5."
    )
    pulse_wave: bool = Field(
        False, description="The beat arrives later along the aorta, at the speed of the age."
    )
    helix: float | None = Field(
        None,
        ge=-1,
        le=1,
        description="Fastest turn of the blood in the arch over its speed on the axis; unset: none.",
    )
    disease: AortaDiseaseSchema | None = Field(None, description="Of the aorta; unset: none.")

    @property
    def nets(self) -> tuple[str, ...]:
        return (AORTA, LUNGS) if self.tree == "both" else (self.tree,)

    @field_validator("age_years", "output_l_min")
    @classmethod
    def ordered(cls, value: Range, info: Any) -> Range:
        low, high = {"age_years": (18, 90), "output_l_min": (0.5, 30)}[info.field_name]
        if not low <= value[0] or not value[1] <= high:
            raise ValueError(f"great_vessels.{info.field_name}: {value} leaves {low} to {high}")
        return _ordered(info.field_name, value)

    @field_validator("helix")
    @classmethod
    def turns(cls, value: float | None) -> float | None:
        if value == 0:
            raise ValueError("great_vessels.helix: 0 does not turn: leave it out")
        return value


DEFAULTS = GreatVesselsSchema()


def _check_aneurysm(one: Any, slab: Any, where: str) -> None:
    """Refuse an aneurysm of the abdomen whose middle lies above or below ``slab`` in the mean patient."""
    library = extension_submodule(where, "aorta_disease", ("diseased_aorta",))
    net = mean_nets(_HOST[one.name])["aorta"]
    way, at, _ = net.parts["aorta"].dense(1.0)
    place = library.diseased_aorta(net, one.name, one.severity[1]).record["at_mm"]
    height, (low, high) = float(at[way.searchsorted(place), 2]), slab_ends_mm(slab)
    if not low < height < high:
        raise ValueError(
            f"{where}.disease: {one.name} lies {height:.0f} mm from the reference slice, outside the slab "
            f"from {low:g} to {high:g} mm"
        )


def _check_slab(physics: Any, slab: Any, where: str) -> None:
    """The blood of an arch that the slab cuts would leave it and come back."""
    (low, high), need = slab_ends_mm(slab), reach_of(physics)
    if low > need.low_mm or high < need.high_mm:
        raise ValueError(
            f"{where}.branching: the slab reaches from {low:g} to {high:g} mm, and must hold the "
            f"{' and '.join(physics.chest.nets)} of a thorax from {need.low_mm:.0f} to {need.high_mm:.0f} mm: "
            "raise partitions or slice_mm"
        )


def _check_disease(row: Any, slab: Any, anatomies: list[str], where: str) -> None:
    one = row.vessel_physics.great_vessels.disease
    host = _HOST.get(one.name, "thorax")
    if anatomies != [host]:
        raise ValueError(
            f"{where}.disease: {one.name} is of the aorta of {host}, not of {anatomies}"
        )
    if row.jet is not None and row.jet.vessel in mean_nets(host)[NETS_OF[host].nets[0]].parts:
        raise ValueError(f"{where}.disease: jet narrows the same aorta; state one of the two")
    valve = one.name in ("valve_stenosis", "bicuspid_valve")
    if valve and getattr(row, "profile", "plug") != "plug":
        raise ValueError(f"{where}.disease: the jet of a valve needs profile: plug")
    if host in _HOST.values():
        _check_aneurysm(one, slab, where)


def _check_chest(row: Any, slab: Any, where: str) -> None:
    physics = row.vessel_physics
    if stated := sorted(set(row.speeds) & set(NETS_OF["thorax"].nets)):
        raise ValueError(f"{where}.great_vessels.output_l_min sets the speeds of {stated}")
    if row.jet is not None and net_part("thorax", row.jet.vessel)[0] not in physics.chest.nets:
        raise ValueError(
            f"{where}.great_vessels: {row.jet.vessel!r} of jet is not in {', '.join(physics.chest.nets)}"
        )
    if physics.walls:
        raise ValueError(
            f"{where}.walls: the library holds no strain of the arteries of a thorax; its aorta has "
            "great_vessels.pulse_wave"
        )
    _check_slab(physics, slab, where)


def _check_block(row: Any, slab: Any, anatomies: list[str], key: str) -> None:
    great, chest = row.vessel_physics.great_vessels, "thorax" in anatomies
    if not row.vessel_physics.branching:
        raise ValueError(f"{key} is of a net of arteries: state branching")
    of_aorta = [n for n in ("pulse_wave", "helix", "disease") if getattr(great, n)]
    if of_aorta and AORTA not in great.nets:
        raise ValueError(f"{key}: {of_aorta} are of the aorta, which tree: {great.tree} leaves out")
    if great.disease is not None:
        _check_disease(row, slab, anatomies, key)
    elif not chest:
        raise ValueError(f"{key} is of a thorax: none is listed")
    set_here = great.model_dump(exclude_defaults=True, exclude={"disease"})
    if not chest and set_here:
        raise ValueError(f"{key}: {sorted(set_here)} are of a thorax: none is listed")
    if great.pulse_wave and getattr(row, "heart_phases", 1) == 1:
        raise ValueError(f"{key}.pulse_wave needs phase_contrast.heart_phases above 1")


def check_great_vessels(row: Any, slab: Any, anatomies: list[str], where: str) -> None:
    """Refuse at load, by the YAML path ``where`` of ``vessel_physics``, what its great vessels cannot do."""
    physics = row.vessel_physics
    if physics.great_vessels is not None:
        _check_block(row, slab, anatomies, f"{where}.great_vessels")
    chest = "thorax" in anatomies and physics.branching
    other = [n for n in ("aneurysm", "plaque", "separation") if getattr(physics, n)]
    if other and (chest or physics.chest.disease):
        raise ValueError(
            f"{where}.{other[0]} is not simulated in the net of a thorax, nor with great_vessels.disease"
        )
    if chest:
        _check_chest(row, slab, where)
