"""``data.scanner_twin.connected_body``: one simulated person from head to pelvis, of whom an item images a
plane that may cut several anatomies. ``spectramr_io.connected_body`` owns the body. SIMULATED."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from spectramr.config.schemas.data.scanner_twin_draw_patient import class_row, further_diseases

__all__ = [
    "BODY",
    "BODY_CLASSES",
    "ConnectedBodySchema",
    "body_sex",
    "check_connected_body",
    "listed_anatomies",
    "person_classes",
]

#: The anatomy of the class, as ``spectramr_io.connected_body`` names it in a record.
BODY = "connected_body"
#: The anatomies it holds.
_HELD = ("prostate", "abdomen", "thorax", "neck", "brain")
#: What a part may put in the place of another: a thorax has no infarcts and no coronary arteries, and a
#: body with a female pelvis is that of a woman.
_INSTEAD = {"heart": "thorax", "female_pelvis": "prostate"}
#: Class name to (anatomy, pathology, stage), as ``patient_twin.list_patients`` spells its rows.
BODY_CLASSES: dict[str, tuple[str, str, str | None]] = {
    f"{BODY}/healthy": (BODY, "healthy", None),
    f"{BODY}/diseased": (BODY, "diseased", None),
}


class ConnectedBodySchema(BaseModel):
    """The plane that the items of ``connected_body/healthy`` and ``connected_body/diseased`` image."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    plane: Literal["coronal", "sagittal", "axial"] = Field(
        "coronal",
        description="Rows run to the feet, in an axial plane to the back; columns to the left, in a "
        "sagittal plane to the back.",
    )
    centre_mm: tuple[float, float, float] = Field(
        (0.0, 0.0, 0.0),
        description="Centre of the image (x left, y back, z head) from the reference slice of the abdomen; "
        "the prostate lies at z -220, the thorax at 190, the neck at 380 and the brain at 560.",
    )
    parts: list[str] = Field(
        default_factory=list,
        description="Patient classes of connected_body/diseased, one per anatomy, such as "
        "thorax/pneumonia; an anatomy that is not named is healthy. A heart, such as heart/infarct/chronic, "
        "takes the place of the thorax, and a female_pelvis that of the prostate; either may be healthy, "
        "also for connected_body/healthy.",
    )


def person_classes(config: Any) -> list[str]:
    """The classes of ``config.patients``, with those of its parts in the place of a connected body."""
    ordinary = [p for p in config.patients if p not in BODY_CLASSES]
    if config.connected_body is None:
        return ordinary
    parts = config.connected_body.parts
    named = {_INSTEAD.get(a, a) for a in (class_row(p)[0] for p in parts)}
    others = (f"{anatomy}/healthy" for anatomy in _HELD if anatomy not in named)
    return [*ordinary, *parts, *others]


def body_sex(config: Any) -> str:
    """The sex of the connected body of ``config``, which its pelvis gives."""
    parts = config.connected_body.parts
    return "female" if "female_pelvis" in {class_row(p)[0] for p in parts} else "male"


def listed_anatomies(config: Any) -> set[str]:
    """The anatomies imaged at a height of their own, not as a part of a connected body."""
    return {class_row(p)[0] for p in config.patients if p not in BODY_CLASSES}


def check_connected_body(config: Any) -> None:
    """Refuse a body without its class or the other way round, and what acts on one anatomy alone."""
    key, row = f"scanner_twin.{BODY}", config.connected_body
    asked = [p for p in config.patients if class_row(p)[0] == BODY]
    if unknown := [p for p in asked if p not in BODY_CLASSES]:
        raise ValueError(
            f"{key}: {unknown} are not of {list(BODY_CLASSES)}; name diseases in parts"
        )
    if bool(asked) != (row is not None):
        raise ValueError(
            f"{key} is read by the classes {list(BODY_CLASSES)}: declare both or neither"
        )
    if row is None:
        return
    well = [p for p in row.parts if class_row(p)[1] == "healthy" and not further_diseases(p)]
    if unsaid := [p for p in well if class_row(p)[0] in _HELD]:
        raise ValueError(f"{key}.parts {unsaid}: a part that is not named is healthy")
    if (len(well) < len(row.parts)) != (f"{BODY}/diseased" in asked):
        raise ValueError(
            f"{key}.parts are the diseases of {BODY}/diseased: declare both or neither"
        )
    names = [class_row(p)[0] for p in row.parts]
    if out := sorted(set(names) - {*_HELD, *_INSTEAD}):
        held = [*_HELD, *_INSTEAD]
        raise ValueError(f"{key}.parts: {out} have no place in a body; it holds {held}")
    for name, other in _INSTEAD.items():
        if {name, other} <= set(names):
            raise ValueError(f"{key}.parts: a {name} takes the place of the {other}; name one")
    if len(set(names)) != len(names):
        raise ValueError(f"{key}.parts names an anatomy twice: {row.parts}")
    for name in ("susceptibility", "patients_draw", "blood_flow", "generators", "inserted_lesions",
                 "magnetic_tissue", "published_values", "fibres"):  # fmt: skip
        if getattr(config, name):
            raise ValueError(
                f"{key} is not offered with scanner_twin.{name}, which acts on one anatomy"
            )
    if (options := config.patient_options) is None:
        return
    if options.interaction is not None:
        raise ValueError(f"{key} is not offered with scanner_twin.patient_options.interaction")
    if options.sex not in (None, sex := body_sex(config)):
        raise ValueError(
            f"{key}: patient_options.sex is {options.sex!r} and the pelvis of the body {sex}; "
            "a female_pelvis in parts makes it a woman's"
        )
