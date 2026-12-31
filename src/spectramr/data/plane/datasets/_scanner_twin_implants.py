"""``data.scanner_twin.implants`` in the tissue maps and the condition of an item. ``spectramr_io`` owns the
metal, its field and its shielding. All data is SIMULATED."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
from typing import Any, NamedTuple

from spectramr.config.schemas.data.scanner_twin_implants import implant_row
from spectramr.config.schemas.data.scanner_twin_options import stated
from spectramr.data.plane.datasets._scanner_twin_carried import b0_direction
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.plane.datasets._scanner_twin_magnetic import more_field

__all__ = ["ImplantField", "implant_facts", "same_metal", "with_implant_field", "with_implants"]

_KNOB = "implants"
#: The name of the implant in the record of the maps that hold it.
_HELD = "implant_row"
#: The metal itself does not depend on the grid of its field, so its place is asked for on the coarsest.
_COARSEST = 16


class ImplantField(NamedTuple):
    """Off-resonance (Hz), its spread in a voxel along x, y and z, and the share of the transmit field
    that is left; None: all of it."""

    b0_hz: Any
    spread_hz: Any
    b1_scale: Any


#: A field is that of the metal and the grid alone, so the patients of a class share it.
_FIELDS: OrderedDict[tuple, ImplantField] = OrderedDict()
_SIZE = 32


def _fitted(row: Any, maps: Any, **options: Any) -> Any:
    shapes = part(_KNOB, "implant_shapes", ("implant",))
    side = {"left": 1, "right": -1}[row.side]
    device = shapes.implant(row.kind, tuple(row.at_mm), side=side, metal=row.metal)
    near = row.rf_shielding
    library = part(_KNOB, "metal_implant", ("with_implant",))
    return library.with_implant(
        maps, device, rf_shielding=near and (near.share, near.reach_mm), **options
    )


def _placed(row: Any, maps: Any) -> Any:
    """``maps`` with the metal, and with the field that they had."""
    several = isinstance(maps, list)
    fitted = _fitted(row, maps, cells=_COARSEST).maps
    pairs = zip(fitted if several else [fitted], maps if several else [maps], strict=True)
    out = [replace(m, b0_hz=old.b0_hz, record={**m.record, _HELD: row}) for m, old in pairs]
    return out if several else out[0]


def with_implants(config: Any, patient_class: str, maps: Any) -> Any:
    """``maps``, one slice's or the list of a slab's, with the implant of the class."""
    found = implant_row(config, patient_class)
    return maps if found is None else _placed(found[1], maps)


def same_metal(maps: Any, like: Any) -> Any:
    """``maps``, the patient of ``like`` drawn again, with the implant that ``like`` has."""
    row = like.record.get(_HELD)
    return maps if row is None else _placed(row, maps)


def _field(row: Any, maps: Any, along: Any = None) -> ImplantField:
    """The field of ``row`` over ``maps`` in a static field ``along`` (None: the anatomy's), kept for the other patients seen on this grid."""
    layers = maps if isinstance(maps, list) else [maps]
    one = layers[0]
    grid = (tuple(one.pd.shape), tuple(map(float, one.fov_mm)), float(one.slice_mm), one.field_t)
    heights = tuple(float(m.record["slice_z_mm"]) for m in layers)
    key = (
        row.model_dump_json(),
        one.record["anatomy"],
        grid,
        heights,
        str(one.pd.device),
        type(maps),
        along,
    )
    made = _FIELDS.pop(key, None)  # put back last; another loader thread may drop entries
    if made is None:
        import torch

        bare = [replace(m, b0_hz=None) for m in layers]
        found = _fitted(row, bare if isinstance(maps, list) else bare[0], b0=along)
        held = found.maps if isinstance(maps, list) else [found.maps]
        field = [m.b0_hz for m in held]
        made = ImplantField(
            torch.stack(field) if isinstance(maps, list) else field[0], found.b0_spread_hz,
            None if row.rf_shielding is None else found.b1_scale,
        )  # fmt: skip
    while len(_FIELDS) >= _SIZE:
        _FIELDS.popitem(last=False)
    _FIELDS[key] = made
    return made


def with_implant_field(config: Any, condition: Any, maps: Any) -> Any:
    """``condition`` with the fields of the implant in ``maps``, in the place of those of another slice. They
    lie with the errors of the scanner, so a target loses all of them or none."""
    row = (
        (maps[0] if isinstance(maps, list) else maps).record.get(_HELD) if config.implants else None
    )
    if row is None:
        return condition
    new, old = _field(row, maps, b0_direction(condition.scanner)), condition.implant
    change = new.b0_hz if old is None else new.b0_hz - old.b0_hz
    condition = more_field(condition._replace(implant=new), change)
    fields = {"b0_spread_hz": new.spread_hz}
    if new.b1_scale is not None:
        b1 = condition.scanner.b1_scale
        fields["b1_scale"] = (b1 if old is None else b1 / old.b1_scale) * new.b1_scale
    return condition._replace(scanner=replace(condition.scanner, **fields))


def implant_facts(config: Any) -> dict[str, Any]:
    """What provenance says of the implants; empty without one."""
    if not config.implants:
        return {}
    metals = part(_KNOB, "implant_shapes", ("METALS",)).METALS
    return {
        _KNOB: {
            "devices": {key: stated(row) for key, row in config.implants.items()},
            "susceptibility_ppm": {name: metal.ppm for name, metal in metals.items()},
            "shapes": "ASSUMPTIONS of spectramr_io.implant_shapes",
        }
    }
