"""Scan values of a ``classical_recon`` method, stated once in ``data.acquisition_metadata``.

An image series states TE, TI, delays or the flip angles one per image; a method's own ``tr``,
``te``, ``b0``, ``delay``, ``tau`` or ``flip_angle`` parameter is one of those values, so ``solver_params``
does not state it again.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from spectramr.data.index.scan_records import checked_values, inline_defaults

__all__ = ["field_strength_conflict", "parameter_values", "scan_values", "with_scan_parameters"]

#: The fields a method reads.
_FIELDS = ("TE", "TR", "TI", "FA", "B0", "PLD", "LD", "asl_label", "offset_ppm", "mt_state")
#: Parameter -> the field that states it, the position of its value there and the factor to its unit.
_PARAMETERS = {
    "tr": ("TR", 0, 1.0),
    "tr1": ("TR", 0, 1.0),
    "tr2": ("TR", 1, 1.0),
    "flip_angle": ("FA", 0, 1.0),
    "te": ("TE", 0, 1.0),
    "b0": ("B0", 0, 1.0),
    "delay": ("PLD", 0, 1e-3),
    "tau": ("LD", 0, 1e-3),
}
#: The order of the images for the methods whose documentation fixes it: 1 with the MT pulse. The
#: library cannot tell the order from the images.
_MT_ORDER = {"mtr": (0.0, 1.0), "mtsat": (0.0, 0.0, 1.0)}
#: The flip angle of each image over ``flip_angle``, for the methods whose documentation fixes it.
_ANGLES = {"b1_dam": (1.0, 2.0), "b1_afi": (1.0, 1.0)}


def scan_values(data: Any) -> dict[str, list[float]]:
    """``{field: values}`` as the config states them: TE, TR, TI, PLD, LD (ms), FA (deg), B0 (T),
    offset_ppm, asl_label and mt_state.

    Raises:
        ValueError: when a field can only be in another unit, or holds what is none of its states.
    """
    stated = inline_defaults(getattr(data, "acquisition_metadata", None))
    where = "data.acquisition_metadata.defaults"
    return {f: checked_values(f, stated[f], f"{where}.{f}") for f in _FIELDS if f in stated}


def field_strength_conflict(config: Any) -> str | None:
    """Why the field the images were scanned at contradicts ``physics.field_strength``, else
    ``None``. The default of ``field_strength`` states nothing."""
    physics = getattr(config, "physics", None)
    scanned = scan_values(getattr(config, "data", None)).get("B0")
    named = getattr(physics, "model_fields_set", ())
    if not scanned or physics is None or "field_strength" not in named:
        return None
    stated = physics.field_strength
    if all(math.isclose(b0, stated, rel_tol=1e-3) for b0 in scanned):
        return None
    return (
        f"data.acquisition_metadata.defaults.B0 is {scanned} T and physics.field_strength {stated} "
        "T: state one field."
    )


def parameter_values(method: Any, data: Any) -> dict[str, list[float]]:
    """The stated TR and FA, and of the other fields those the constructor of ``method`` reads."""
    from spectramr_io import solvers

    fields = {"TR", "FA", *({"mt_state"} if method in _MT_ORDER else ())}
    if method in solvers.list_solvers():
        fields |= {_PARAMETERS[key][0] for key in _needed(solvers.solver_meta(method))}
    return {field: values for field, values in scan_values(data).items() if field in fields}


def _needed(meta: Mapping[str, Any]) -> list[str]:
    """The parameters the method requires that the data block states."""
    return [k for k in _PARAMETERS if meta["parameters"].get(k, {}).get("required")]


def with_scan_parameters(
    meta: Mapping[str, Any], params: Mapping[str, Any], scan: Mapping[str, Sequence[float]] | None
) -> dict[str, Any]:
    """``solver_params`` and the scan values the method requires as parameters.

    Raises:
        ValueError: when ``params`` states one itself, the data block does not, or the block's
            list is not what the method reads.
    """
    out, name = dict(params), meta["name"]
    if (order := _MT_ORDER.get(name)) is not None:
        said = tuple((scan or {}).get("mt_state", ()))
        if said != order:
            raise ValueError(
                f"classical_recon: {name!r} reads its images in the order mt_state {list(order)} (1: "
                "with the MT pulse): state it in data.acquisition_metadata.defaults.mt_state and "
                f"list the images so; got {list(said) or None}."
            )
    for key in _needed(meta):
        field, position, scale = _PARAMETERS[key]
        where = f"data.acquisition_metadata.defaults.{field}"
        if key in params:
            raise ValueError(f"classical_recon: {name!r} takes {key} from {where}; state it there.")
        values = list((scan or {}).get(field, ()))
        if not values:
            raise ValueError(
                f"classical_recon: {name!r} needs {where} (enabled: true, source: yaml_inline)."
            )
        if key in ("tr1", "tr2"):
            if len(values) != 2:
                raise ValueError(f"classical_recon: {name!r} needs two values in {where}.")
            wanted = values
        else:
            wanted = _expected(name, key, values)
        if len(values) != len(wanted) or any(
            not math.isclose(a, b, rel_tol=1e-3) for a, b in zip(values, wanted, strict=True)
        ):
            raise ValueError(f"classical_recon: {name!r} needs {where} {wanted}, got {values}.")
        out[key] = scale * values[position]
    return out


def _expected(name: str, key: str, values: list[float]) -> list[float]:
    """What the list must be for ``key`` to stand for the whole series."""
    if key == "flip_angle" and name in _ANGLES:
        return [values[0] * ratio for ratio in _ANGLES[name]]
    return [values[0]] * len(values)
