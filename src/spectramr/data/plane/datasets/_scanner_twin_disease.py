"""What ``data.scanner_twin`` adds to a ``spectramr_io.patient_twin.PatientSpec``: the spread of the
tissue values and of a head's height, finer structures, age, and further diseases (``anatomy/pathology[/stage]+pathology[/stage]``). SIMULATED."""

from __future__ import annotations

from dataclasses import fields, replace
from functools import lru_cache
from typing import Any

from spectramr.config.schemas.data.scanner_twin_connected_body import BODY_CLASSES
from spectramr.config.schemas.data.scanner_twin_draw_patient import (
    class_row,
    drawn_fields,
    further_diseases,
)
from spectramr.config.schemas.data.scanner_twin_kinds import ITEM_KINDS
from spectramr.config.schemas.data.scanner_twin_patient_options import ENHANCED, rule_holds
from spectramr.config.schemas.data.scanner_twin_rodent import RODENTS
from spectramr.data.plane.datasets._scanner_twin_heart import function_of
from spectramr.data.plane.datasets._scanner_twin_library import part, twin_library
from spectramr.data.plane.datasets._scanner_twin_structure import (
    brain_t1,
    structure_facts,
    structure_of,
)

__all__ = [
    "class_row",
    "classes_of",
    "further_diseases",
    "healthy_spec",
    "patient_facts",
    "require_patient_options",
    "sample_patient",
    "small_record",
    "with_patient_options",
]


def _need(spec: Any, field: str, knob: str) -> None:
    if field not in {f.name for f in fields(spec)}:
        raise ValueError(
            f"scanner_twin.{knob} needs a spectramr_io whose PatientSpec has {field!r}; "
            "install the version the project pins or a later one"
        )


def with_patient_options(config: Any, spec: Any, patient_class: str | None = None) -> Any:
    """``spec`` with the function of its heart, ``tissue_cv``, ``head_height_cv`` and ``knee_adc`` of
    ``config``, its ``patient_options`` and, given its class, the class's further diseases."""
    more = further_diseases(patient_class) if patient_class is not None else []
    several = rule_holds(spec.anatomy, [spec.pathology, *(name for name, _ in more)])
    out = structure_of(config.patient_options, spec, several=several) | brain_t1(config, spec)
    if (heart := function_of(config, spec)) is not None:
        out["heart"] = heart
    if (spread := config.tissue_cv) is not None:
        _need(spec, "tissue_cv", "tissue_cv")
        out["tissue_cv"] = spread
    if config.head_height_cv is not None and spec.anatomy == "brain":
        _need(spec, "head_height_cv", "head_height_cv")
        out["head_height_cv"] = config.head_height_cv
    if config.knee_adc and spec.anatomy == "knee":
        _need(spec, "knee_adc", "knee_adc")
        out["knee_adc"] = True
    if more:
        _need(spec, "also", "patients")
        disease = part("patients", "patient_twin", ("Disease",)).Disease
        agent = config.patient_options is not None and config.patient_options.contrast_agent
        out["also"] = tuple(
            disease(name, stage, contrast_agent=agent and name in ENHANCED) for name, stage in more
        )
    return replace(spec, **out) if out else spec


def small_record(spec: Any) -> dict[str, Any]:
    """What the library says of the patient ``spec`` once drawn: on a few cells, fine enough for any lesion."""
    library = twin_library()[2]
    return library.render_patient(spec, matrix=160, fov_mm=96.0, field_t=3.0, oversample=1).record


@lru_cache(maxsize=256)
def _brought(anatomy: str, pathology: str, stage: str | None) -> tuple[str, ...]:
    """The structures that the library draws with a disease that lies in them, unasked."""
    if "+" in pathology:  # read from the record of drawn maps, which lists them
        return ()
    ill = twin_library()[2].PatientSpec(anatomy, pathology, 0, stage=stage)
    return tuple(small_record(ill).get("details") or ())


def sample_patient(config: Any, name: str, field_t: float) -> Any:
    """The maps of one patient of the class ``name`` with the options of ``config``, before any scan."""
    patients, (anatomy, pathology, stage) = twin_library()[2], class_row(name)
    spec = patients.PatientSpec(anatomy, pathology, 0, stage=stage)
    return patients.render_patient(
        with_patient_options(config, spec, name), matrix=config.matrix,
        fov_mm=config.fov_mm[anatomy], field_t=field_t,
    )  # fmt: skip


def healthy_spec(spec: Any) -> Any:
    """The same patient without any disease, with the structures that the diseases brought along."""
    ill = [(d.pathology, d.stage) for d in (spec, *spec.also) if d.pathology != "healthy"]
    brought = (name for row in ill for name in _brought(spec.anatomy, *row))
    out: dict[str, Any] = {
        "pathology": "healthy", "stage": None, "severity": None, "hours": None, "also": (),
        "contrast_agent": False, "interaction": None, "details": tuple(dict.fromkeys((*spec.details, *brought))),
    }  # fmt: skip
    if (heart := getattr(spec, "heart", None)) is not None:  # what an infarct does to it goes too
        plain = type(heart)()
        out["heart"] = replace(
            heart, wall_motion=plain.wall_motion, scar_thickness=plain.scar_thickness
        )
    return replace(spec, territory=None, **out)


def classes_of(names: list[str], volunteers: Any) -> dict[str, tuple[str, str, str | None]]:
    """The row of the first disease of each class. A class the library does not list is refused,
    unless its patients are ``volunteers``; the library owns which diseases may share one."""
    valid = {tuple(row) for row in twin_library()[2].list_patients()}
    rows = {}
    for name in names:
        rows[name] = row = class_row(name)
        ours = row[0] in RODENTS or name in BODY_CLASSES or name in volunteers
        if row not in valid and not ours:
            known = sorted(map(str, valid)) + sorted(volunteers)
            raise ValueError(f"scanner_twin.patients: {name!r} is not one of {known}")
        more = further_diseases(name)
        if more and row[1] == "healthy":
            raise ValueError(f"scanner_twin.patients: {name!r}: a healthy patient has no disease")
        for pathology, stage in more:
            if pathology == "healthy" or (row[0], pathology, stage) not in valid:
                raise ValueError(
                    f"scanner_twin.patients: {name!r}: {pathology!r} (stage {stage!r}) is not a "
                    f"further disease of a {row[0]}"
                )
    return rows


def require_patient_options(scanner: Any) -> None:
    """Render one patient of each class that is ill or has these options at every field, before any scan:
    the library owns the largest cell of a small lesion, the largest spread (T2 stays below T1) and
    which diseases share a patient."""
    config, patients = scanner.config, twin_library()[2]
    volumes = part("item", "patient_volume", ("render_volume",)).render_volume
    drawn = {tuple(row) for row in patients.list_patients()}
    for name, (anatomy, pathology, stage) in scanner.classes.items():
        if name in BODY_CLASSES:  # ``require_body`` draws it
            continue
        spec = patients.PatientSpec(anatomy, pathology, 0, stage=stage)
        several = bool(further_diseases(name))
        if (
            config.tissue_cv is None
            and not several
            and not structure_of(config.patient_options, spec)
            and (pathology == "healthy" or (anatomy, pathology, stage) not in drawn)
        ):
            continue
        spec = with_patient_options(config, spec, name)
        grid = {"matrix": config.matrix, "fov_mm": config.fov_mm[anatomy]}
        for field_t in drawn_fields(config):
            try:
                if ITEM_KINDS[config.item].slab:
                    volumes(spec, slices=1, slice_mm=5.0, field_t=field_t, **grid)
                else:
                    patients.render_patient(spec, field_t=field_t, **grid)
            except ValueError as exc:
                raise ValueError(
                    f"scanner_twin.patients {name!r} with tissue_cv {config.tissue_cv} and "
                    f"patient_options {config.patient_options} cannot be rendered at {field_t:g} T: {exc}"
                ) from exc


def patient_facts(config: Any) -> dict[str, Any]:
    """What provenance says of these options; an option left off leaves no entry."""
    out: dict[str, Any] = {}
    if config.tissue_cv is not None:
        out["tissue_cv"] = config.tissue_cv
    if config.head_height_cv is not None:
        out["head_height_cv"] = {
            "cv": config.head_height_cv,
            "ASSUMED": "independent of length and width; skull and lesions stretch with the brain",
        }
    if config.patient_options is not None:
        out["patient_options"] = structure_facts(config.patient_options)
    if config.knee_adc:
        out["knee_adc"] = "ASSUMED values of spectramr_io.patient_twin"
    if config.susceptibility_shim != 2:
        out["susceptibility_shim"] = config.susceptibility_shim
    if config.patient_field is not None:
        out["patient_field"] = config.patient_field
    if isinstance(config.r2_prime, dict):
        others = "ASSUMPTIONS of spectramr_io.functional_tissue"
        out["r2_prime"] = {"per_s_at_3t": config.r2_prime, "tissues_not_named": others}
    if config.inserted_lesions:
        rows = {name: row.model_dump(mode="json") for name, row in config.inserted_lesions.items()}
        out["inserted_lesions"] = {"ranges": rows, "values": "ratios at 3 T, used at every field"}
    if combined := [name for name in config.patients if "+" in name]:
        out["several_diseases"] = {
            name: [class_row(name)[1:], *further_diseases(name)] for name in combined
        }
    return out
