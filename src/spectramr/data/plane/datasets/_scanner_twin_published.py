"""``data.scanner_twin.published_values`` in the maps and tables of an item. ``spectramr_io.published_values``
owns every number and its source. All data is SIMULATED."""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.data.scanner_twin_draw_patient import class_row, drawn_fields
from spectramr.config.schemas.data.scanner_twin_published import blood_tables
from spectramr.config.schemas.data.scanner_twin_tissue import GIVEN
from spectramr.core.blood_tables import BLOOD_TABLES, blood_table
from spectramr.data.plane.datasets._scanner_twin_disease import sample_patient
from spectramr.data.plane.datasets._scanner_twin_implants import same_metal
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.plane.datasets._scanner_twin_magnetic import same_iron

__all__ = [
    "measured_table",
    "published_facts",
    "require_perfused",
    "require_published",
    "same_tissue",
    "with_published_values",
]

_KNOB = "published_values"
#: Name in the configuration to the table of the library.
_TABLES = {**{name: row[0] for name, row in BLOOD_TABLES.items()}, "anisotropy": "ANISOTROPY"}


def _library() -> Any:
    return part(_KNOB, "published_values", ("with_published", "FOUND", *_TABLES.values()))


def measured_table(config: Any, name: str) -> Any:
    """The table ``name`` the run asks for (``core.blood_tables``); None, the library's own, where it asks for none."""
    asked = config.published_values is not None and name in config.published_values
    if name not in BLOOD_TABLES:
        return getattr(_library(), _TABLES[name]) if asked else None
    row = config.patient_options
    chosen = row is not None and (row.organ_perfusion or row.rest_unperfused)
    return blood_table(config, name) if asked or chosen else None


def require_perfused(config: Any) -> None:
    """Refuse a patient with a tissue that a protocol of its anatomy needs a missing blood value of."""
    if not blood_tables(config):
        return
    ops = part("patients", "tissue_ops", ("require_values", "with_nuclei"))
    for name in config.patients:
        anatomy, pathology, _ = class_row(name)
        if pathology in GIVEN or not (tables := blood_tables(config, anatomy)):
            continue
        maps = sample_patient(config, name, drawn_fields(config)[0])
        for kind in tables:
            free = () if kind == "permeability" else ("blood",)
            try:
                ops.require_values(maps, ops.with_nuclei(blood_table(config, kind)), kind, but=free)
            except ValueError as exc:
                raise ValueError(
                    f"scanner_twin.patients {name}: {exc}. patient_options.organ_perfusion: true gives those of an "
                    "abdomen, a prostate and a female pelvis; rest_unperfused: true gives every other tissue none"
                ) from exc


def _changed(maps: Any) -> Any:
    out = _library().with_published(maps)
    return list(out) if isinstance(maps, list) else out


def with_published_values(config: Any, maps: Any) -> Any:
    """``maps``, one slice's or the list of a slab's, as rendered, with the measured tissue values."""
    asked = config.published_values is not None and "tissue" in config.published_values
    return _changed(maps) if asked else maps


def same_tissue(maps: Any, like: Any) -> Any:
    """``maps``, the patient of ``like`` drawn again, with the measured values, iron and metal of ``like``."""
    maps = same_iron(maps if like.record.get("published") is None else _changed(maps), like)
    return same_metal(maps, like)


def _changes(config: Any, name: str, maps: Any) -> bool:
    """Whether the measured values ``name`` differ from the assumed ones in a tissue of ``maps``."""
    if name == "brain_t1":
        return True  # check_published wants a brain, and the study has its tissues
    if name == "tissue":
        return bool(_library().with_published(maps).record["published"])
    mask = part(_KNOB, "tissue_ops", ("tissue_mask",)).tissue_mask
    return any(bool(mask(maps, tissue).any()) for tissue in _library().FOUND[_TABLES[name]])


def require_published(config: Any) -> None:
    """Refuse a table that holds no measured value of any tissue of the patients."""
    names = config.published_values
    if names is None or any(class_row(p)[1] in GIVEN for p in config.patients):
        return
    field_t = drawn_fields(config)[0]
    rendered = [sample_patient(config, name, field_t) for name in config.patients]
    for name in names:
        try:
            read = [_changes(config, name, maps) for maps in rendered]
        except ValueError as exc:  # pools of water and fat in one cell
            raise ValueError(f"scanner_twin.{_KNOB}: {name}: {exc}") from exc
        if not any(read):
            raise ValueError(
                f"scanner_twin.{_KNOB}: {name} has no measured value of a tissue of {config.patients}"
            )


def published_facts(config: Any) -> dict[str, Any]:
    """What provenance says of the block; empty without it."""
    if config.published_values is None:
        return {}
    return {
        _KNOB: {
            "tables": list(config.published_values),
            "values": "spectramr_io.published_values: measured, each with its DOI; a tissue it lacks keeps "
            "the library's ASSUMED value",
        }
    }
