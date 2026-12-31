"""``data.scanner_twin.patient_options`` as ``spectramr_io.patient_twin`` takes it: finer structures, an
age and a sex drawn once per patient, its lungs and tissue values, and how its diseases act on each other.
All data is SIMULATED."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_connected_body import person_classes
from spectramr.config.schemas.data.scanner_twin_draw_patient import class_row
from spectramr.config.schemas.data.scanner_twin_patient_options import (
    AGED,
    BREATHED,
    ENHANCED,
)
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.plane.datasets._scanner_twin_ranges import choice, span
from spectramr.data.plane.datasets._twin_generators import derived_seed

__all__ = ["brain_t1", "recorded_structure", "require_structure", "structure_facts", "structure_of"]


def _library(module: str, name: str) -> Any:
    return getattr(part("patient_options", module, (name,)), name)


def _offered(anatomies: set[str]) -> set[str]:
    """The details that the library draws in any of ``anatomies``."""
    rows = _library("patient_twin", "list_details")()
    return {name for name, anatomy in rows if anatomy in anatomies}


def _person(age: float, sex: str, ageing: float = 0.0) -> Any:
    library = part("patient_options", "demographics", ("Demographics",))
    return library.Demographics(age, sex, ageing=ageing)


def _sex(row: Any, anatomy: str, u: float) -> str:
    return row.sex or ("male" if anatomy == "prostate" else choice(("female", "male"), u))


def structure_of(row: Any, spec: Any, *, several: bool = False) -> dict[str, Any]:
    """The fields of ``PatientSpec`` that ``row`` gives the patient ``spec``, who has ``several``
    diseases or not: a function of its seed."""
    out: dict[str, Any] = {}
    if row is None:
        return out
    offered = _offered({spec.anatomy}) if row.details else set()
    if asked := [name for name in row.details if name in offered]:
        out["details"] = tuple(dict.fromkeys((*spec.details, *asked)))
    if row.tissue_scale:
        out["tissue_scale"] = tuple(row.tissue_scale.items())
    if row.age_years is not None and spec.anatomy in AGED:
        gen = generator_from_seed(derived_seed(spec.seed, "demographics"))
        u_age, u_sex = torch.rand(2, generator=gen).tolist()
        sex, ageing = _sex(row, spec.anatomy, u_sex), row.ageing_per_decade
        out["demographics"] = _person(span(row.age_years, u_age), sex, ageing)
    if row.lungs is not None and spec.anatomy in BREATHED:
        out["lungs"] = _library("lung_breath", "LungBreath")(**row.lungs.model_dump())
    if row.contrast_agent and spec.pathology in ENHANCED:
        out["contrast_agent"] = True
    if several and row.interaction is not None and spec.anatomy in _interacting(row.interaction):
        out["interaction"] = row.interaction
    return out


def brain_t1(config: Any, spec: Any) -> dict[str, Any]:
    """The ``tissue_scale`` that gives the brain ``spec`` the T1 of one study at 3 T, where it is asked for."""
    asked = config.published_values is not None and "brain_t1" in config.published_values
    if not asked or spec.anatomy != "brain":
        return {}
    return {"tissue_scale": _library("published_values", "brain_t1_scale")()}


def _interacting(rule: str) -> Any:
    """The anatomies whose diseases the library lets act on each other by ``rule``."""
    return _library("disease_interaction", "INTERACTIONS")[rule]


def recorded_structure(record: dict[str, Any]) -> dict[str, Any]:
    """The structures and the person, read from the record of rendered maps."""
    out: dict[str, Any] = {"details": tuple(record.get("details", ()))}
    if (held := record.get("demographics")) is not None:
        ageing = held.get("ageing_per_decade", 0.0)
        out["demographics"] = _person(held["age_years"], held["sex"], ageing)
    if (scale := record.get("tissue_scale")) is not None:
        out["tissue_scale"] = tuple((name, tuple(four)) for name, four in scale)
    return out


def require_structure(config: Any) -> None:
    """Refuse a structure that no anatomy of the run has, and an age the library holds no sizes for."""
    if (row := config.patient_options) is None:
        return
    offered = _offered({p.split("/")[0] for p in person_classes(config)})
    if unread := sorted(set(row.details) - offered):
        raise ValueError(
            f"scanner_twin.patient_options.details {unread}: the anatomies of patients have "
            f"{sorted(offered)}"
        )
    options_of = _library("demographics", "options_of")
    spec_of = _library("patient_twin", "PatientSpec")
    for name in person_classes(config) if row.age_years else ():
        if (anatomy := class_row(name)[0]) not in AGED:
            continue
        for age in row.age_years:
            person = _person(age, _sex(row, anatomy, 0.0), row.ageing_per_decade)
            try:
                options_of(spec_of(*class_row(name)[:2], 0, demographics=person))
            except ValueError as exc:
                raise ValueError(
                    f"scanner_twin.patient_options.age_years of {name}: {exc}"
                ) from exc


def structure_facts(row: Any) -> dict[str, Any]:
    """What provenance says of ``row``."""
    out = row.model_dump(mode="json", exclude_defaults=True)
    if row.age_years is not None:
        out["ASSUMED"] = "ages uniform in the range; T1 and T2 those of every adult"
        if row.age_years[0] < 18 or row.ageing_per_decade:
            out["ASSUMED"] = (
                "ages uniform in the range; T1 and T2 of a brain from spectramr_io.age_tables"
            )
    return out
