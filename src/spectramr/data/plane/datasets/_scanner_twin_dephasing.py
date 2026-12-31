"""``data.scanner_twin.r2_prime: published`` or ``assumed``: the R2' of every tissue of a patient, put
in the tissue maps so that each scan of them loses it. The rates are those of ``spectramr_io``. A series
takes the name itself, and a table of rates belongs to a play (``_scanner_twin_play``). All data is
SIMULATED."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from spectramr.config.schemas.data.scanner_twin_connected_body import BODY_CLASSES
from spectramr.config.schemas.data.scanner_twin_draw_patient import drawn_fields
from spectramr.config.schemas.data.scanner_twin_tissue import GIVEN, dephasing_source
from spectramr.data.plane.datasets._measured_patients import MEASURED_CLASSES
from spectramr.data.plane.datasets._scanned_patients import volunteer_maps
from spectramr.data.plane.datasets._scanner_twin_connected_body import body_sample
from spectramr.data.plane.datasets._scanner_twin_disease import class_row, sample_patient
from spectramr.data.plane.datasets._scanner_twin_library import part, with_fields
from spectramr.data.plane.datasets._scanner_twin_magnetic import magnetic_names

__all__ = ["dephased", "dephasing_facts", "magnetic_rates", "unmeasured_dephasing"]

_KNOB = "r2_prime"
#: What ``tissue_dephasing`` calls a rate that rests on a measured T2* of the tissue.
_MEASURED = ("measured", "interpolated")


def magnetic_rates(
    names: Iterable[str], field_t: float = 3.0, record: Mapping[str, Any] | None = None
) -> dict[str, float]:
    """The R2' in 1/s of those of ``names`` that are blood, calcium or iron: it follows from their
    susceptibility, that of ``record`` where it names one, and no table of tissues holds it."""
    library = part(_KNOB, "blood_products", ("MAGNETIC", "r2_prime_per_s"))
    return {
        n: library.r2_prime_per_s(n, record or {}, field_t) for n in names if n in library.MAGNETIC
    }


def _assumed(maps: Any) -> dict[str, float]:
    library = part(_KNOB, "tissue_dephasing", ("R2_PRIME_3T", "OTHER_3T"))
    field_t, names = float(maps.field_t), maps.label_names
    rates = {n: library.R2_PRIME_3T.get(n, library.OTHER_3T) * field_t / 3.0 for n in names}
    return rates | magnetic_rates(names, field_t, maps.record)


def dephased(config: Any, maps: Any, like: Any = None) -> Any:
    """``maps``, one slice's or a list of the slices of one patient, with the R2' of their tissues; the
    same object where ``config`` names none or they have it already. ``like`` are maps of the same
    patient in another pose, whose rates are kept."""
    source = dephasing_source(config)
    first = maps[0] if isinstance(maps, list) else maps
    if source is None or getattr(first, "r2_prime", None) is not None:
        return maps
    stack = maps if isinstance(maps, list) else [maps]
    if source == "published":
        library = part(_KNOB, "tissue_dephasing", ("with_r2_prime",))
        stack = library.with_r2_prime(stack, source)
        rates = stack[0].r2_prime
    else:
        rates = _assumed(first)
    if like is not None:
        rates = {**rates, **like.r2_prime}
    stack = [with_fields(m, r2_prime=rates) for m in stack]
    return stack if isinstance(maps, list) else stack[0]


def _rendered(config: Any) -> dict[tuple[str, float], dict[str, dict[str, Any]]]:
    """``{(class, field): {tissue: its rate and what it rests on}}`` of one simulated patient of every
    class at every field of the run."""
    rates_of = part(_KNOB, "tissue_dephasing", ("tissue_rates",)).tissue_rates
    found = {}
    for name in config.patients:
        if class_row(name)[1] in GIVEN:
            continue
        draw = body_sample if name in BODY_CLASSES else sample_patient
        for field_t in drawn_fields(config):
            maps = draw(config, name, field_t)
            found[name, field_t] = rates_of([maps], "published")[1]
    return found


def unmeasured_dephasing(config: Any) -> list[str]:
    """Why ``published`` does not serve a class at a field: no tissue of it has a measured T2* there."""
    if dephasing_source(config) != "published":
        return []
    try:
        rendered = _rendered(config)
    except ValueError as exc:  # a pixel too coarse for the disease
        return [f"r2_prime published: {exc}"]
    return [
        f"r2_prime published: no T2* of a tissue of {name} was measured at {field_t:g} T; "
        "'assumed' takes R2' in proportion to the field"
        for (name, field_t), note in rendered.items()
        if not any(row["status"] in _MEASURED for row in note.values())
    ]


def _read(scanner: Any, people: Mapping[str, tuple[int, str]]) -> dict[tuple[str, float], Any]:
    """What :func:`_rendered` gives, of one of the ``people`` read from files for every class."""
    rates_of = part(_KNOB, "tissue_dephasing", ("tissue_rates",)).tissue_rates
    found = {}
    for name, who in people.items():
        # A measured patient keeps the field it was measured at.
        fields = drawn_fields(scanner.config)
        for field_t in fields[:1] if name in MEASURED_CLASSES else fields:
            maps = volunteer_maps(scanner, name, *who, field_t, disease=False)
            layers = list(getattr(maps, "layers", (maps,)))
            found[name, float(maps.field_t)] = rates_of(layers, "published")[1]
    return found


def dephasing_facts(
    config: Any, scanner: Any = None, people: Mapping[str, tuple[int, str]] | None = None
) -> dict[str, Any]:
    """What provenance says of the option: its source and, for ``published``, the rate of every tissue
    and whether it was measured; empty where the option names nothing. ``people``: ``(seed, volunteer)``
    of one patient of ``scanner`` for each class that is read from files."""
    if (source := dephasing_source(config)) is None:
        return {}
    if source == "assumed":
        return {
            "r2_prime": {"source": source, "values": "ASSUMPTIONS of spectramr_io.tissue_dephasing"}
        }
    found = _rendered(config) | _read(scanner, people or {})
    for (name, field_t), note in found.items():
        # These are rendered without what ``inserted_lesions`` and ``magnetic_tissue`` put in.
        for kind, rate in magnetic_rates(magnetic_names(config, name), field_t).items():
            note[kind] = {"r2_prime_per_s": rate, "status": "assumption"}
    tissues = {f"{name} at {field_t:g} T": note for (name, field_t), note in found.items()}
    return {
        "r2_prime": {
            "source": source,
            "values": "spectramr_io.tissue_dephasing, status of each below, for one patient a class",
            "tissues": tissues,
        }
    }
