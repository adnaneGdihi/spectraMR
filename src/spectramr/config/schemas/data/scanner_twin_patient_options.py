"""``data.scanner_twin.patient_options``: finer structures, age, sex, breathing lungs, tissue values and
interacting diseases of a simulated patient. ``spectramr_io.patient_twin`` owns the names and the ranges.
SIMULATED."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from spectramr.config.schemas.data.scanner_twin_connected_body import (
    listed_anatomies,
    person_classes,
)
from spectramr.config.schemas.data.scanner_twin_draw_patient import (
    class_row,
    further_diseases,
    refuse_real_patients,
)
from spectramr.config.schemas.data.scanner_twin_grid import slice_of
from spectramr.config.schemas.data.scanner_twin_heart import heart_row
from spectramr.config.schemas.data.scanner_twin_options import LATE
from spectramr.config.schemas.data.scanner_twin_published import blood_is_read
from spectramr.config.schemas.data.scanner_twin_volume import slab_ends_mm, slab_of

__all__ = [
    "AGED",
    "BREATHED",
    "ENHANCED",
    "PatientLungsSchema",
    "PatientOptionsSchema",
    "check_patient_structure",
    "rule_holds",
]

#: Anatomy, lowest and highest cut, mm from the reference slice, that shows a structure which misses that
#: slice. Measured on the library's patients, children and aged ones included.
_HEIGHTS_MM = {
    "sinuses": ("brain", -60.0, -10.0),
    "hippocampus": ("brain", -30.0, -10.0),
    "atria": ("heart", 28.0, 100.0),
    "valves": ("heart", 25.0, 31.0),
    "fetal_organs": ("fetus", 24.0, 118.0),
}
#: The same of diseases that miss the reference slice of every patient.
_LESIONS_MM = {"abdomen/gallstones": (-51.0, -21.0), "brain/epilepsy_sclerosis": (-30.0, -10.0)}
#: The anatomies that ``spectramr_io.demographics`` gives sizes by age and sex.
AGED = ("brain", "heart", "prostate")
#: The anatomies whose lungs ``spectramr_io.lung_breath`` fills.
BREATHED = ("heart", "thorax")
#: The anatomies whose organs ``spectramr_io.body_perfusion`` holds.
_PERFUSED = ("abdomen", "female_pelvis", "prostate")
#: Diseases of a brain that change it without a lesion.
_APART = {"dementia", "hydrocephalus"}
#: The diseases of a spine that act on each other.
_DISC = {"disc_degeneration", "disc_herniation"}
#: The diseases with a lesion that takes up contrast agent.
ENHANCED = ("abscess", "meningioma", "metastases", "tumour")


class PatientLungsSchema(BaseModel):
    """``spectramr_io.lung_breath.LungBreath``: lungs that thin out as they fill."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rest_ml: float = Field(2800.0, gt=0, description="Air and tissue at the end of a breath out.")
    tidal_ml: float = Field(500.0, ge=0, description="What a full breath adds; at most rest_ml.")


class PatientOptionsSchema(BaseModel):
    """Each option acts on the anatomies that have it; the others of the run are unchanged."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    details: list[str] = Field(
        default_factory=list,
        description="Structures drawn beyond the plain anatomy: sinuses, gyri, hippocampus (brain), "
        "ligaments, patellar_cartilage (knee), pancreas (abdomen), atria, valves, coronary_arteries "
        "(heart), fetal_organs (fetus), true_shape (abdomen, prostate, brain, lumbar_spine, neck): parts that lie "
        "and are shaped as in a body.",
    )
    age_years: tuple[float, float] | None = Field(
        None,
        description="Range of the age, drawn once per patient: 0 to 85 of a brain, 20 to 70 of a heart, "
        "18 to 85 of a prostate.",
    )
    sex: Literal["male", "female"] | None = Field(
        None,
        description="Sex of every patient with an age; unset: drawn, one in two, and male for a prostate.",
    )
    ageing_per_decade: float = Field(
        0.0, ge=0, le=0.2,
        description="Share by which T1 and T2 of a brain rise in every ten years after 60; an assumption.",
        json_schema_extra=LATE,
    )  # fmt: skip
    lungs: PatientLungsSchema | None = Field(
        None,
        description="Beside a heart or in a thorax: the lungs lose density as they fill; needs physiology.breathing.",
        json_schema_extra=LATE,
    )
    tissue_scale: dict[str, tuple[float, float, float, float]] = Field(
        default_factory=dict,
        description="Factors on T1, T2, PD and ADC of named tissues, such as white_matter.",
        json_schema_extra=LATE,
    )
    organ_perfusion: bool = Field(
        False,
        description="The organs of an abdomen, a prostate and a female pelvis take up blood and contrast agent, by "
        "assumptions of the library.",
        json_schema_extra=LATE,
    )
    rest_unperfused: bool = Field(
        False,
        description="Tissues for which the library has no blood flow, perfusion fraction or uptake of contrast agent have "
        "none; unset: a run that reads a value of one is refused.",
        json_schema_extra=LATE,
    )
    contrast_agent: bool = Field(
        False,
        description="A brain tumour, meningioma, abscess and metastases are drawn as they are after contrast agent, at one "
        "moment; protocols.*.contrast_minutes gives the uptake of every tissue over time in its place.",
        json_schema_extra=LATE,
    )
    interaction: Literal["combined"] | None = Field(
        None,
        description="combined: a brain tumour or haemorrhage displaces the lesions of the other diseases "
        "of its patient and the changes of the rest multiply, and the herniation of a degenerated disc "
        "has lost T2; unset: the later disease hides the earlier.",
    )


def _imaged_mm(config: Any, anatomy: str) -> tuple[float, float]:
    """Lowest and highest point of ``anatomy`` that ``config`` images, mm from the reference slice."""
    thick = slice_of(config, anatomy)
    low, high = (config.patients_draw and config.patients_draw.slice_z_mm) or (0.0, 0.0)
    if config.item == "stack":
        high = (config.neighbor_slices or 0) * thick
        low = -high
    elif config.item == "cine":
        high = (config.cine.slices - 1) / 2 * (thick + config.cine.slice_gap_mm)
        low = -high
    elif (slab := slab_of(config)) is not None:
        return slab_ends_mm(slab)
    elif (run := config.functional) is not None:
        thick, below = run.slice_mm, run.slices // 2
        low, high = -below * thick, (run.slices - 1 - below) * thick
    return low - thick / 2, high + thick / 2


def _check_lesion_heights(config: Any) -> None:
    """Refuse a disease that no slice of the run shows in any patient."""
    if config.patients_draw is not None and config.patients_draw.through_lesion:
        return
    for name in config.patients:
        anatomy, pathology, _ = class_row(name)
        if (span := _LESIONS_MM.get(f"{anatomy}/{pathology}")) is None:
            continue
        low, high = _imaged_mm(config, anatomy)
        if low >= span[1] or high <= span[0]:
            raise ValueError(
                f"scanner_twin.patients: {name!r} lies {span[0]:g} to {span[1]:g} mm from the reference slice, "
                f"and the run images {low:g} to {high:g} mm; give scanner_twin.patients_draw.through_lesion"
                ", its slice_z_mm, or a thicker slab"
            )


def _check_heights(config: Any, key: str) -> None:
    for name in config.patient_options.details:
        if name not in _HEIGHTS_MM:
            continue
        anatomy, bottom, top = _HEIGHTS_MM[name]
        if anatomy not in listed_anatomies(
            config
        ):  # none, or a part of a body that is cut in a plane
            continue
        low, high = _imaged_mm(config, anatomy)
        if (low < top and high > bottom) or (name == "sinuses" and config.susceptibility):
            continue
        raise ValueError(
            f"{key}.details: {name} lie {bottom:g} to {top:g} mm from the reference slice, and the run "
            f"images {low:g} to {high:g} mm; give scanner_twin.patients_draw.slice_z_mm or a thicker slab"
            + (", or susceptibility for the field of their air" if name == "sinuses" else "")
        )


def _check_person(config: Any, row: Any, key: str) -> None:
    if row.age_years is None:
        for name in ("sex", "ageing_per_decade"):
            if getattr(row, name):
                raise ValueError(f"{key}.{name} needs age_years")
        return
    if row.age_years[0] > row.age_years[1]:
        raise ValueError(f"{key}.age_years must not descend: {row.age_years}")
    aged = [p for p in person_classes(config) if class_row(p)[0] in AGED]
    if not aged:
        raise ValueError(f"{key}.age_years is read by {', '.join(AGED)}: none is listed")
    if row.ageing_per_decade and not any(class_row(p)[0] == "brain" for p in aged):
        raise ValueError(f"{key}.ageing_per_decade is read by brains: none is listed")
    if sized := [p for p in aged if class_row(p)[0] == "heart" and heart_row(config, p)]:
        raise ValueError(
            f"{key}.age_years and scanner_twin.heart_function both set the size of {sized}; give one"
        )


def _check_lungs(config: Any, row: Any, key: str) -> None:
    if row.lungs is None:
        return
    if not any(class_row(p)[0] in BREATHED for p in person_classes(config)):
        raise ValueError(f"{key}.lungs lie beside a heart or in a thorax: none is listed")
    if config.physiology is None or not config.physiology.breathing:
        raise ValueError(f"{key}.lungs change with the breath: needs physiology.breathing")
    if row.lungs.tidal_ml > row.lungs.rest_ml:
        raise ValueError(f"{key}.lungs: tidal_ml is at most rest_ml, the reach of the drawn motion")


def _check_perfusion(config: Any, row: Any, key: str) -> None:
    if not (row.organ_perfusion or row.rest_unperfused):
        return
    if row.organ_perfusion and not any(class_row(p)[0] in _PERFUSED for p in person_classes(config)):
        raise ValueError(f"{key}.organ_perfusion is of {', '.join(_PERFUSED)}: none is listed")
    if not blood_is_read(config):
        raise ValueError(
            f"{key}.{'organ_perfusion' if row.organ_perfusion else 'rest_unperfused'} is read by a protocol with contrast_minutes or asl, and by scanner_twin.ivim "
            "without a fraction: the run has none"
        )


def _check_agent(config: Any, row: Any, key: str) -> None:
    if not row.contrast_agent:
        return
    names = [
        n for p in config.patients for n in (class_row(p)[1], *(d for d, _ in further_diseases(p)))
    ]
    if not set(names) & set(ENHANCED):
        raise ValueError(
            f"{key}.contrast_agent is taken up by {', '.join(ENHANCED)}: none is listed"
        )
    if config.item == "course" or config.tracer is not None:
        raise ValueError(
            f"{key}.contrast_agent is of one moment: a course and a tracer series have their own"
        )
    if late := sorted(n for n, p in config.protocols.items() if p.contrast_minutes is not None):
        raise ValueError(
            f"{key}.contrast_agent and contrast_minutes of protocols {late} both give it"
        )


def rule_holds(anatomy: str, names: list[str]) -> bool:
    """Whether the library lets the diseases ``names`` of one patient act on each other: in a brain two with lesions,
    in a spine those of a disc."""
    if anatomy == "lumbar_spine":
        return set(names) >= _DISC
    return anatomy == "brain" and len(set(names) - _APART) > 1


def _interacts(patient_class: str) -> bool:
    """Whether the diseases of ``patient_class`` can act on each other."""
    anatomy, first, _ = class_row(patient_class)
    return rule_holds(anatomy, [first, *(name for name, _ in further_diseases(patient_class))])


def check_patient_structure(config: Any) -> None:
    """Refuse an option that no patient of ``config`` can read, and a disease that no slice shows."""
    _check_lesion_heights(config)
    if (row := config.patient_options) is None:
        return
    key = "scanner_twin.patient_options"
    if not row.model_dump(exclude_defaults=True):
        raise ValueError(f"{key} sets nothing: remove it")
    refuse_real_patients(config, key)
    _check_person(config, row, key)
    _check_lungs(config, row, key)
    _check_perfusion(config, row, key)
    _check_agent(config, row, key)
    if row.interaction is not None and not any(_interacts(p) for p in config.patients):
        raise ValueError(
            f"{key}.interaction needs a brain of several diseases whose lesions can meet, or a "
            "lumbar spine with disc_degeneration and disc_herniation, in patients"
        )
    _check_heights(config, key)
