"""``data.scanner_twin.inserted_lesions``: a synthetic lesion put into the tissue maps of a class, such
as a measured volunteer's or a healthy patient's. SIMULATED; its values are ratios at 3 T."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, field_validator

from spectramr.config.schemas.data.scanner_twin_generators import choice_key, chosen

__all__ = [
    "HOSTS",
    "InsertedLesionSchema",
    "check_inserted_lesions",
    "check_placed",
    "inserted_row",
]

_BRAIN = ("white_matter", "cortical_grey", "deep_grey", "cerebellar_white", "cerebellar_grey")


class _Host(NamedTuple):
    anatomy: str
    #: Where the centre is drawn unless ``tissues`` says so.
    tissues: tuple[str, ...]
    #: What the lesion may cover.
    within: tuple[str, ...]


_WHITE = _Host("brain", ("white_matter",), _BRAIN)
_ANY = _Host("brain", ("white_matter", "cortical_grey"), _BRAIN)
_BLED = _Host("brain", ("white_matter", "deep_grey"), _BRAIN)
_CARTILAGE = _Host("knee", ("cartilage",), ("cartilage",))
#: The kinds of ``spectramr_io.lesion_insert.KINDS`` to where each lies.
HOSTS: dict[str, _Host] = {
    "ms_lesion": _WHITE,
    "stroke_acute": _ANY,
    "stroke_subacute": _ANY,
    "stroke_chronic": _ANY,
    "tumour_rim": _WHITE,
    "tumour_core": _WHITE,
    "oedema": _WHITE,
    "cartilage_degenerated": _CARTILAGE,
    "cartilage_lost": _CARTILAGE,
    "haemorrhage_hyperacute": _BLED,
    "haemorrhage_acute": _BLED,
    "haemorrhage_early_subacute": _BLED,
    "haemorrhage_late_subacute": _BLED,
    "haemorrhage_chronic": _BLED,
    "haemosiderin": _BLED,
    "microbleed": _Host("brain", _BRAIN, _BRAIN),
    "calcification": _BLED,
}
if TYPE_CHECKING:
    Kind = str
else:
    Kind = Literal[tuple(HOSTS)]


class InsertedLesionSchema(BaseModel):
    """An irregular disc, drawn per patient, that takes the values of ``kind``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Kind = Field(description="What the lesion is: its values and its label.")
    radius_mm: tuple[float, float] = Field(description="Range of the radius, drawn per lesion.")
    count: tuple[int, int] = Field((1, 1), description="Range of the number of lesions.")
    share: float = Field(1.0, gt=0, le=1, description="Share of the patients that get any.")
    irregularity: float = Field(0.3, ge=0, lt=1, description="Largest change of the radius.")
    edge_mm: float = Field(1.0, ge=0, description="Width of the edge; 0: sharp.")
    tissues: list[str] | None = Field(
        None, min_length=1, description="Tissues a centre is drawn in; unset: those of the kind."
    )

    @field_validator("radius_mm", "count")
    @classmethod
    def ordered(cls, value: tuple, info: Any) -> tuple:
        if not 0 < value[0] <= value[1]:
            raise ValueError(f"inserted_lesions.{info.field_name} must be 0 < low <= high: {value}")
        return value

    def sites(self) -> tuple[str, ...]:
        return tuple(self.tissues) if self.tissues else HOSTS[self.kind].tissues

    def within(self) -> tuple[str, ...]:
        """The tissues the lesion may cover."""
        return HOSTS[self.kind].within


def inserted_row(config: Any, patient_class: str) -> InsertedLesionSchema | None:
    """The lesion put into ``patient_class``: that of the longest key that is it or a prefix."""
    found = chosen(config.inserted_lesions, patient_class)
    return found and found[1]


def _labels_of(config: Any, patient: str) -> list[str] | None:
    """The tissues the maps of a scanned person name; None for a patient whose labels are the twin's."""
    pathology = patient.split("/")[1]
    if pathology == "labelled":
        return list(config.labelled.names.values())
    if pathology != "scan":
        return None
    row = config.scan and config.scan.labels
    return [] if not row else list(row.names or row.order)


_REMEDY = {"scan": "scan.object: labels", "labelled": "labelled.names"}


def _source(config: Any, patient: str) -> str:
    return f" (scan.object: {config.scan.object})" if patient.endswith("/scan") else ""


def check_placed(
    config: Any, where: str, key: str, kind: str, host: _Host, sites: tuple[str, ...]
) -> None:
    """The class ``key`` is one of the run, whose maps have the tissues ``sites`` that ``kind`` lies in."""
    matched = [p for p in config.patients if choice_key([key], p)]
    if not matched:
        raise ValueError(f"{where}: no patient class of {config.patients} is it or starts with it")
    if unknown := sorted(set(sites) - set(host.within)):
        raise ValueError(f"{where}.tissues {unknown}: {kind} lies in {list(host.within)}")
    for patient in matched:
        if patient.split("/")[0] != host.anatomy:
            raise ValueError(
                f"{where}: {kind} is a lesion of the {host.anatomy}, not of {patient!r}"
            )
        names = _labels_of(config, patient)
        if names is not None and not set(sites) & set(names):
            raise ValueError(
                f"{where}: the maps of {patient!r}{_source(config, patient)} label none "
                f"of {list(sites)}; they need {_REMEDY[patient.split('/')[1]]} with that tissue"
            )


def check_inserted_lesions(config: Any) -> None:
    """Every key names a class of the run whose maps have the tissues its lesion lies in."""
    for key, row in config.inserted_lesions.items():
        where = f"scanner_twin.inserted_lesions.{key}"
        check_placed(config, where, key, row.kind, HOSTS[row.kind], row.sites())
