"""``data.scanner_twin.magnetic_tissue`` in the tissue maps and the condition of an item: haematomas,
microbleeds, iron, and their off-resonance. ``spectramr_io`` owns all three. All data is SIMULATED."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import replace
from functools import cache
from hashlib import sha1
from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_draw_patient import class_row
from spectramr.config.schemas.data.scanner_twin_inserted import HOSTS, inserted_row
from spectramr.config.schemas.data.scanner_twin_magnetic_tissue import bleed_row, magnetic_field
from spectramr.config.schemas.data.scanner_twin_options import stated
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._scanner_twin_carried import b0_direction
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.plane.datasets._scanner_twin_ranges import span, whole
from spectramr.data.plane.datasets._twin_generators import derived_seed

__all__ = [
    "magnetic_facts", "magnetic_names", "more_field", "require_magnetic", "same_iron", "with_magnetic_field",
    "with_magnetic_tissue",
]  # fmt: skip

_KNOB = "magnetic_tissue"


def _bled(row: Any, maps: Any, seed: int) -> Any:
    """``maps``, of one slice, with the blood that the patient ``seed`` draws from ``row``."""
    gen = generator_from_seed(seed)
    u_share, u_age, u_radius, u_count = torch.rand(4, generator=gen).tolist()
    site, shape, small = torch.randint(0, 2**62, (3,), generator=gen).tolist()
    if u_share >= row.share:
        return maps
    blood = part(_KNOB, "haemorrhage", ("insert_haemorrhage", "insert_microbleeds"))
    if (one := row.haematoma) is not None:
        library = part(_KNOB, "lesion_insert", ("irregular_mask", "random_site"))
        host = HOSTS["haemorrhage_acute"]
        inside = part(_KNOB, "tissue_ops", ("tissue_mask",)).tissue_mask(maps, *host.within)
        centre = library.random_site(maps, site, *host.tissues)
        mask = library.irregular_mask(maps, centre, span(one.radius_mm, u_radius), seed=shape)
        maps = blood.insert_haemorrhage(
            maps, mask & inside, age_days=span(one.age_days, u_age), mass_effect=one.mass_effect
        )
    if (many := row.microbleeds) is not None:
        maps = blood.insert_microbleeds(
            maps,
            whole(many.count, u_count),
            seed=small,
            radius_mm=many.radius_mm,
            tissues=tuple(many.tissues or HOSTS["microbleed"].tissues),
        )
    return maps


def _iron(maps: Any, load: dict[str, float]) -> Any:
    out = part(_KNOB, "brain_iron", ("with_iron",)).with_iron(maps, load=load)
    return list(out) if isinstance(maps, list) else out


def with_magnetic_tissue(config: Any, patient_class: str, seed: int, maps: Any) -> Any:
    """``maps``, one slice's or the list of a slab's, with the blood and the iron of the patient ``seed``."""
    row = config.magnetic_tissue
    if row is None or class_row(patient_class)[0] != "brain":
        return maps
    if (bleed := bleed_row(config, patient_class)) is not None:
        maps = _bled(bleed, maps, derived_seed(seed, "magnetic_tissue.bleeds"))
    if row.iron is None:
        return maps
    # Last: a lesion takes its cells from the deep grey matter, which this names anew.
    gen = generator_from_seed(derived_seed(seed, "magnetic_tissue.iron"))
    shares = torch.rand(len(row.iron), generator=gen).tolist()
    pairs = zip(row.iron.items(), shares, strict=True)
    return _iron(maps, {name: span(ends, u) for (name, ends), u in pairs})


def same_iron(maps: Any, like: Any) -> Any:
    """``maps``, the patient of ``like`` drawn again, with the iron that ``like`` has."""
    load = like.record.get("iron_load")
    return maps if load is None else _iron(maps, load)


#: The dipole field takes most of the time of an item, and a patient comes back in other items.
_FIELDS: OrderedDict[tuple, torch.Tensor] = OrderedDict()
_SIZE = 64


def _b0(maps: Any, along: Any = None) -> torch.Tensor:
    """The library's field of ``maps``, kept under all that it is made of:
    labels, their ppm, the grid and the direction ``along`` of the static field (None: the anatomy's)."""
    layers = maps if isinstance(maps, list) else [maps]
    one = layers[0]
    labels = torch.stack([m.labels for m in layers]).cpu().numpy()
    ppm = tuple(tuple(sorted(m.record.get("susceptibility_ppm", {}).items())) for m in layers)
    grid = tuple(map(float, (*one.fov_mm, one.slice_mm, one.field_t)))
    key = (
        sha1(labels.tobytes()).digest(), labels.shape, tuple(m.label_names for m in layers), ppm, grid,
        one.record.get("anatomy"), str(one.pd.device), isinstance(maps, list), along,
    )  # fmt: skip
    made = _FIELDS.pop(key, None)  # put back last; another loader thread may drop entries
    if made is None:
        library = part(_KNOB, "tissue_susceptibility", ("susceptibility_b0",))
        made = library.susceptibility_b0(maps, along)
    while len(_FIELDS) >= _SIZE:
        _FIELDS.popitem(last=False)
    _FIELDS[key] = made
    return made


def more_field(condition: Any, change: Any) -> Any:
    """``condition`` with ``change`` (Hz) added to what the patient makes and takes along, if the item
    keeps that apart, else to the field of the scanner."""
    if condition.carried is not None:
        return condition._replace(carried=condition.carried + change)
    scanner = condition.scanner
    return condition._replace(scanner=replace(scanner, b0_hz=scanner.b0_hz + change))


def with_magnetic_field(config: Any, condition: Any, maps: Any) -> Any:
    """``condition`` with the off-resonance of the blood, calcium and iron of ``maps``, in the place of
    any that it had: of one slice or of every layer of a slab. It lies with that of the gas, so a
    target loses both or neither."""
    if not magnetic_field(config):
        return condition
    field = _b0(maps, b0_direction(condition.scanner))
    change = field if condition.magnetic is None else field - condition.magnetic
    return more_field(condition._replace(magnetic=field), change)


@cache
def _stages(low: float, high: float) -> tuple[str, ...]:
    """The labels of blood between two ages, the rim of old blood included."""
    library = part(_KNOB, "blood_products", ("STAGES", "stage_of", "HAEMOSIDERIN"))
    first, last = library.stage_of(low), library.stage_of(high)
    names = [name for _, name in library.STAGES]
    found = tuple(names[names.index(first) : names.index(last) + 1])
    return (*found, library.HAEMOSIDERIN) if found[-1] == names[-1] else found


def magnetic_names(config: Any, patient_class: str) -> Iterable[str]:
    """The labels that ``inserted_lesions`` and ``magnetic_tissue`` can put into a patient of the class."""
    if (row := inserted_row(config, patient_class)) is not None:
        yield row.kind
    if (bleed := bleed_row(config, patient_class)) is not None:
        yield from _stages(*bleed.haematoma.age_days) if bleed.haematoma is not None else ()
        yield from ("microbleed",) if bleed.microbleeds is not None else ()
    block = config.magnetic_tissue
    if block is not None and block.iron is not None and class_row(patient_class)[0] == "brain":
        yield from part(_KNOB, "brain_iron", ("IRON_MG_KG",)).IRON_MG_KG


def require_magnetic(config: Any) -> None:
    """Put the smallest and the largest bleed of every entry into a healthy brain of the run's grid, before any
    scan: the library owns how small a body a cell shows."""
    if (row := config.magnetic_tissue) is None or not row.bleeds:
        return
    patients = part(_KNOB, "patient_twin", ("PatientSpec", "render_patient"))
    maps = patients.render_patient(
        patients.PatientSpec("brain", "healthy", 0),
        matrix=config.matrix, fov_mm=config.fov_mm["brain"], field_t=config.field_t,
    )  # fmt: skip
    for key, bleed in row.bleeds.items():
        try:
            _bled(bleed.model_copy(update={"share": 1.0}), maps, 0)
        except ValueError as exc:
            raise ValueError(f"scanner_twin.{_KNOB}.bleeds.{key}: {exc}") from exc


def magnetic_facts(config: Any) -> dict[str, Any]:
    """What provenance says of the block; empty without it."""
    if (row := config.magnetic_tissue) is None:
        return {}
    return {
        _KNOB: {
            **stated(row),
            "values": "spectramr_io.blood_products: susceptibility by age of the blood measured, T1, T2, PD and "
            "ADC ASSUMED; spectramr_io.brain_iron: iron measured, places of the nuclei ASSUMED",
        }
    }
