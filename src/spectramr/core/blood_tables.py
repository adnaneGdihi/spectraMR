"""How each tissue of a simulated patient takes up blood and contrast agent: the tables of ``spectramr_io``
that ``data.scanner_twin.patient_options`` and ``published_values`` choose. Every value is an assumption or
that of the study the library names."""

from __future__ import annotations

from typing import Any

from .native_extension import extension_submodule

__all__ = ["BLOOD_TABLES", "blood_table"]

#: Name in the configuration to the library's table, the module that holds it and the value of no perfusion.
BLOOD_TABLES: dict[str, tuple[str, str, Any]] = {
    "cerebral_blood_flow": ("CBF", "tissue_flow", 0.0),
    "perfusion": ("PERFUSION", "tissue_flow", 0.0),
    "permeability": ("PERMEABILITY", "tissue_micro", (0.0, 1.0, 0.0)),
}


def _library(knob: str, module: str, name: str) -> Any:
    user = f"data.scanner_twin.{knob} needs a spectramr_io with {module}.{name}"
    return getattr(extension_submodule(user, module, (name,)), name)


def blood_table(config: Any, name: str) -> dict[str, Any]:
    """The table ``name`` of a run: the assumed values or the measured ones (``published_values``), before them
    the organs of the trunk (``organ_perfusion``) and nothing for every other tissue (``rest_unperfused``)."""
    own, module, nothing = BLOOD_TABLES[name]
    measured = config.published_values is not None and name in config.published_values
    out = dict(_library("published_values", "published_values" if measured else module, own))
    if (options := config.patient_options) is None:
        return out
    if options.organ_perfusion:
        out = {**_library("patient_options.organ_perfusion", "body_perfusion", own), **out}
    if options.rest_unperfused:
        rows = _library("patient_options.rest_unperfused", "patient_twin", "tissue_table")()
        out = {**{row["name"]: nothing for row in rows}, **out}
    return out
