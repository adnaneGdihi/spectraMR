"""Whether a solver can be run and scored on the items of a ``solver_items`` manifest.

An item's record says which arrays it holds, in which unit and order, and what its numbers are. The
solver's row says what the method reads and returns. Both are data, so no method is named here, and a
method the library gains is checked by its row.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any

from spectramr.data.index.solver_items_index import stated_items
from spectramr.data.index.solver_items_record import HOLDS, SolverItem, repeats
from spectramr.models.generators.classical_recon_inputs import schema_parameters
from spectramr.models.generators.classical_recon_items import CALL_INPUTS, COMBINED, arrays_read
from spectramr.models.generators.classical_recon_noncartesian import off_grid
from spectramr.models.generators.classical_recon_outputs import (
    COIL_RESOLVED,
    required_arrays,
    returns_maps,
)
from spectramr.models.generators.classical_recon_thermometry import (
    DRIFT_REFERENCE,
    lacks_reference,
    post_solve_arrays,
)
from spectramr.models.generators.classical_recon_volumes import MEAN_FREE_MAPS

__all__ = [
    "ManifestCheck",
    "check_manifest",
    "counted",
    "item_conditions",
    "item_defects",
    "item_parameters",
    "library_names",
    "magnitude_refusal",
    "output_units",
    "score_defects",
]


@dataclass(frozen=True)
class ManifestCheck:
    """What the records of one manifest say about one method."""

    defects: list[str]
    items: int
    simulated: int
    #: Arrays some item states: those the method reads, and those it does not.
    read: list[str]
    unread: list[str]


def _axes(meta: Mapping[str, Any]) -> tuple[str, ...]:
    """The last axes of the method's data, outermost first."""
    if off_grid(meta):
        return (*meta["coupled"], "coil", "sample")
    coil = () if meta["input_domain"] == "image" else ("coil",)
    return (*meta["coupled"], *coil, "row", "column")


def magnitude_refusal(
    meta: Mapping[str, Any], params: Mapping[str, Any], holds: str, model_holds: str = "complex"
) -> str | None:
    """Why data that hold ``holds`` lack a sign or phase the method reads, else ``None``.
    ``model_holds`` is what the dictionary or design of an ``as_model`` method holds."""
    need = meta["needs_phase"]
    wanted = {"none": "magnitude", "sign": "signed", "complex": "complex", "as_model": model_holds}
    if need not in wanted:
        raise ValueError(
            f"classical_recon: {meta['name']!r} states the unknown phase need {need!r}."
        )
    if meta["magnitude_when"] is not None:
        key, value = meta["magnitude_when"]
        if params.get(key, meta["parameters"][key].get("default")) == value:
            return None
    if HOLDS.index(holds) >= HOLDS.index(wanted[need]):
        return None
    return (
        f"{meta['name']} needs {wanted[need]} data (needs_phase: {need}) and these are {holds}: it "
        "would return wrong values and mark them valid."
    )


def _unit_of(unit: str, item: SolverItem, column: int | None = None) -> str | None:
    """A row's unit in the item's terms: ``as_input`` is the data's, ``as_<array>`` that array's;
    ``None`` where the row leaves it to the caller."""
    if unit == "as_input":
        return item.unit
    if unit.startswith("as_") and (stated := item.arrays.get(unit[3:])) is not None:
        if isinstance(stated, tuple):
            return None if column is None or column >= len(stated) else stated[column]
        return stated
    return None if unit == "arbitrary" or unit.startswith("as") else unit


def _array_defects(meta: Mapping[str, Any], item: SolverItem, known: frozenset[str]) -> list[str]:
    name, out = meta["name"], []
    needed = [n for n in (*meta["required"], *required_arrays(meta)) if n not in item.arrays]
    if needed:
        docs = {n: meta["arrays"].get(n, {}).get("doc", "an input of the solve") for n in needed}
        out.append(f"{name} requires {docs}, and the item states only {sorted(item.arrays)}")
    if unknown := sorted(set(item.arrays) - known):
        out.append(f"no solver reads the item's array(s) {unknown}")
    for array in (n for n in arrays_read(meta) if n in item.arrays):
        image = array in ("x_init", "x_ref")
        spec = meta["arrays"].get(array, {"unit": "as_input" if image else ""})
        wanted, stated = _unit_of(spec["unit"], item), item.arrays[array]
        if wanted is None and spec["unit"] != "arbitrary" and stated in ("", ()):
            out.append(f"{name} reads {array!r} {spec['unit']}, and the item states no unit")
        elif wanted is not None and stated != wanted:
            out.append(f"{name} reads {array!r} in {wanted!r}, and the item states {stated!r}")
    return out


def output_units(meta: Mapping[str, Any]) -> dict[str, str]:
    """Every output this route returns of the method, with its unit."""
    units = {o: unit for o, _, unit in meta["outputs"]}
    if not returns_maps(meta) and meta["output_domain"] in COIL_RESOLVED:
        units[COMBINED] = "as_input"
    return units


def score_defects(
    name: str,
    units: Mapping[str, str],
    item: SolverItem,
    score: Sequence[str],
    up_to: Mapping[str, str],
) -> list[str]:
    """Why the outputs of ``units``, returned by ``name``, cannot be scored on ``item``."""
    out = []
    for scored in score:
        reference = item.references.get(scored)
        if reference is None:
            out.append(f"the item has no reference {scored!r}, only {sorted(item.references)}")
            continue
        if reference.output not in units:
            out.append(f"{name} returns {sorted(units)}, not {reference.output!r}")
            continue
        column = None if reference.select is None else reference.select[1]
        wanted = _unit_of(units[reference.output], item, column)
        if wanted is not None and up_to.get(scored) != "scale" and reference.unit != wanted:
            out.append(
                f"{name} returns {reference.output!r} in {wanted!r}, and the reference {scored!r} "
                f"is in {reference.unit!r}"
            )
        if reference.output in MEAN_FREE_MAPS and up_to.get(scored) != "constant":
            out.append(
                f"{reference.output!r} is known only up to a constant: set data.solver_items."
                f"up_to: {{{scored}: constant}}"
            )
    return out


def item_parameters(meta: Mapping[str, Any], given: Mapping[str, Any]) -> dict[str, Any]:
    """``schema_parameters`` on this route, where ``run.seed`` gives a method that draws its seed."""
    return schema_parameters(meta, ({"seed": None} if meta["draws"] else {}) | dict(given))


def item_defects(
    meta: Mapping[str, Any],
    params: Mapping[str, Any],
    given: Mapping[str, Any],
    item: SolverItem,
    score: Sequence[str],
    up_to: Mapping[str, str],
    known: frozenset[str],
) -> list[str]:
    """Why the method cannot be solved on ``item``, or not be scored on it; empty when it can.

    ``params`` are the resolved ones, ``given`` those the arm states, and ``known`` every array and
    parameter name of the library: an item may state more than one method reads, but not a name that
    none does.
    """
    conditions = item_conditions(meta, params, given, item, known)
    units = output_units(meta)
    return [text for _, text in conditions] + score_defects(meta["name"], units, item, score, up_to)


def item_conditions(
    meta: Mapping[str, Any],
    params: Mapping[str, Any],
    given: Mapping[str, Any],
    item: SolverItem,
    known: frozenset[str],
) -> list[tuple[str, str]]:
    """``(kind, text)`` for each requirement the item does not meet; ``kind`` is ``parameter``,
    ``input``, ``sampling`` or ``phase``."""
    name, out = meta["name"], []
    if meta["draws"] and given.get("seed") is not None:
        out.append(("parameter", f"{name} draws from run.seed: remove solver_params.seed"))
    if item.domain != meta["input_domain"]:
        said = f"{name} reads {meta['input_domain']!r} data, and the item holds {item.domain!r}"
        out.append(("input", said))
    axes = _axes(meta)
    if item.axes[-len(axes) :] != axes:
        kind = "sampling" if ("sample" in item.axes) != off_grid(meta) else "input"
        said = f"{name} reads the axes {axes}, outermost first, and the item has {item.axes}"
        out.append((kind, said))
    out += [("input", text) for text in _array_defects(meta, item, known)]
    compared = [n for n in required_arrays(meta) if meta["arrays"][n]["dtype"] == "complex64"]
    holds = [item.array_holds.get(n, "complex") for n in (compared or required_arrays(meta))]
    if reason := magnitude_refusal(
        meta, params, item.holds, max(holds, key=HOLDS.index, default="complex")
    ):
        out.append(("phase", reason.rstrip(".")))
    if unknown := sorted(set(item.parameters) - known):
        out.append(("parameter", f"no solver takes the item's parameter(s) {unknown}"))
    for key, stated in item.parameters.items():
        if key in params and not repeats(stated, params[key]):
            said = (
                f"the item was made with {key} = {stated!r}, and {name} runs with {params[key]!r}"
            )
            out.append(("parameter", said))
    return out


@cache
def library_names() -> frozenset[str]:
    """Every array and parameter some solver of the installed library reads."""
    from spectramr_io import solvers

    names = {*CALL_INPUTS, DRIFT_REFERENCE}
    for method in solvers.list_solvers():
        row = solvers.solver_meta(method)
        names |= {*row["arrays"], *row["parameters"]}
    return frozenset(names)


def counted(text: str, items: Sequence[str]) -> str:
    """``text`` once for all the ``items`` it holds of, with the first of them."""
    return f"{text} (item {items[0]!r}, {len(items)} in all)"


def check_manifest(
    meta: Mapping[str, Any],
    params: Mapping[str, Any],
    given: Mapping[str, Any],
    data: Any,
    drift: int | None = None,
) -> ManifestCheck:
    """The check of every record of ``data``'s manifest, which reads no array file; ``drift`` is
    the arm's ``drift_order``.

    A defect that several items share is reported once, with the first of them.
    """
    first: dict[str, list[str]] = {}
    block, known, simulated, count, stated = data.solver_items, library_names(), 0, 0, set()
    for name, item in stated_items(data.source.index_path):
        count, simulated = count + 1, simulated + item.simulated
        stated |= set(item.arrays)
        found = item_defects(meta, params, given, item, block.score, block.up_to, known)
        lacks = lacks_reference(item.arrays, drift)
        for defect in [*found, *([lacks] if lacks else [])]:
            first.setdefault(defect, []).append(name)
    defects = [counted(text, items) for text, items in first.items()]
    read = {*arrays_read(meta), *post_solve_arrays(drift)}
    return ManifestCheck(defects, count, simulated, sorted(stated & read), sorted(stated - read))
