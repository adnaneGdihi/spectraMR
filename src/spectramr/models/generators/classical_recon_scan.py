"""Scan values of a ``classical_recon`` method, stated once in ``data.acquisition_metadata``.

An image series states TE, TI or the flip angles one per image; a method's own ``tr`` or
``flip_angle`` parameter is one of those values, so ``solver_params`` does not state it again.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from spectramr.data.index.scan_records import as_values, inline_defaults

__all__ = ["PARAMETER_FIELDS", "scan_values", "with_scan_parameters"]

#: A field whose largest value is below this is in another unit: TR or TE in s, TI in s, FA in rad.
_SMALLEST_MAXIMUM = {"TE": 0.5, "TR": 0.5, "TI": 10.0, "FA": math.pi}
#: Parameter -> the field that states it and the position of its value there.
_PARAMETERS = {"tr": ("TR", 0), "tr1": ("TR", 0), "tr2": ("TR", 1), "flip_angle": ("FA", 0)}
#: The fields a method can take a parameter from.
PARAMETER_FIELDS = frozenset(field for field, _ in _PARAMETERS.values())
#: The flip angle of each image over ``flip_angle``, for the methods whose documentation fixes it.
_ANGLES = {"b1_dam": (1.0, 2.0), "b1_afi": (1.0, 1.0)}


def scan_values(data: Any) -> dict[str, list[float]]:
    """``{field: values}`` of TE, TR, TI (ms) and FA (deg) as the config states them.

    Raises:
        ValueError: when a field can only be in seconds or radians.
    """
    stated = inline_defaults(getattr(data, "acquisition_metadata", None))
    out = {}
    for field, low in _SMALLEST_MAXIMUM.items():
        if field not in stated:
            continue
        values = as_values(stated[field])
        if values and 0 < max(values) < low:
            unit = "degrees" if field == "FA" else "ms"
            raise ValueError(
                f"data.acquisition_metadata.defaults.{field} is {values}: state it in {unit}."
            )
        out[field] = values
    return out


def with_scan_parameters(
    meta: Mapping[str, Any], params: Mapping[str, Any], scan: Mapping[str, Sequence[float]] | None
) -> dict[str, Any]:
    """``solver_params`` and the scan values the method requires as parameters.

    Raises:
        ValueError: when ``params`` states one itself, the data block does not, or the block's
            list is not what the method reads.
    """
    needed = [k for k in _PARAMETERS if meta["parameters"].get(k, {}).get("required")]
    out, name = dict(params), meta["name"]
    for key in needed:
        field, position = _PARAMETERS[key]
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
        out[key] = values[position]
    return out


def _expected(name: str, key: str, values: list[float]) -> list[float]:
    """What the list must be for ``key`` to stand for the whole series."""
    if key == "flip_angle" and name in _ANGLES:
        return [values[0] * ratio for ratio in _ANGLES[name]]
    return [values[0]] * len(values)
