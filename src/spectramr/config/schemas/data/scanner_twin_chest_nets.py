"""The two nets of a thorax, which ``spectramr_io.aorta_anatomy`` owns, and what they need of a slab."""

from __future__ import annotations

from functools import lru_cache
from itertools import product
from typing import Any, NamedTuple

from spectramr.core.native_extension import extension_submodule

__all__ = ["AORTA", "LUNGS", "PATIENTS", "chest_cell_mm", "chest_nets", "reach_of"]

AORTA, LUNGS = "thoracic_aorta", "pulmonary_arteries"
#: Patients whose nets are asked for at load.
PATIENTS = 24
_USER = "data.scanner_twin: vessel_physics.branching"


@lru_cache(maxsize=PATIENTS + 1)
def _record(seed: int | None) -> dict[str, Any]:
    """What a patient's chest is drawn from: the courses of its vessels do not depend on the grid."""
    twin = extension_submodule(_USER, "patient_twin", ("PatientSpec", "render_patient"))
    grid = {"matrix": 8, "fov_mm": 400.0, "field_t": 3.0, "oversample": 1}
    return twin.render_patient(twin.PatientSpec("thorax", "healthy", seed or 0), **grid).record


def _aorta(record: dict[str, Any], seed: int | None, **person: Any) -> Any:
    library = extension_submodule(_USER, "aorta_anatomy", ("thoracic_net",))
    return library.thoracic_net(record, seed, **person)


def _lungs(record: dict[str, Any], seed: int | None) -> Any:
    return extension_submodule(_USER, "aorta_anatomy", ("pulmonary_net",)).pulmonary_net(
        record, seed
    )


def chest_nets(seed: int | None) -> dict[str, Any]:
    """Both nets: with the published means, or as ``seed`` draws a patient."""
    record = _record(seed)
    return {AORTA: _aorta(record, seed), LUNGS: _lungs(record, seed)}


class _Reach(NamedTuple):
    #: The largest cell that holds the nets, and the lowest and highest point that the slab must hold.
    cell_mm: float
    low_mm: float
    high_mm: float


@lru_cache(maxsize=32)
def _reach(
    nets: tuple[str, ...], sexes: tuple[str, ...], ages: Any, disease: Any, severity: Any
) -> _Reach:
    """Over the mean nets and those of some patients, at the ends of the ranges."""
    largest = extension_submodule(_USER, "vessel_net", ("largest_cell_mm",)).largest_cell_mm
    ill = (
        disease and extension_submodule(_USER, "aorta_disease", ("diseased_aorta",)).diseased_aorta
    )
    cells, lows, highs = [], [], []
    for seed in (None, *range(PATIENTS)):
        record, held = _record(seed), []
        if AORTA in nets:
            people = product(sexes, sorted(set(ages)))
            held += [_aorta(record, seed, sex=sex, age=age) for sex, age in people]
        sick = (
            [ill(net, disease, s).net for net in held for s in sorted(set(severity))] if ill else []
        )
        if LUNGS in nets:
            held.append(_lungs(record, seed))
        for net in held:
            axis = net.parts[net.reference]
            lows.append(float(axis.points_mm[0, 2]))
            highs.append(float(axis.points_mm[:, 2].max()) + axis.radius_mm)
        cells += [float(largest(one.least_mm().values())) for one in (*held, *sick)]
    return _Reach(min(cells), min(lows), max(highs))


def reach_of(physics: Any) -> _Reach:
    """What the nets that ``physics`` asks for need, for every patient."""
    row, one = physics.chest, physics.chest.disease
    sexes = ("male", "female") if physics.sex == "drawn" else (physics.sex or "male",)
    ill = (one.name, one.severity) if one else (None, (0.0, 0.0))
    return _reach(row.nets, sexes, row.age_years, *ill)


def chest_cell_mm(physics: Any, jets: tuple[Any, ...] = ()) -> float:
    """The largest cell that holds the nets; the library refuses ``jets`` too narrow for a grid itself."""
    return reach_of(physics).cell_mm
