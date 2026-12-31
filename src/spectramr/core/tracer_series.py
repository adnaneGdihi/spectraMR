"""The patient at each image of ``item: tracer`` and the true maps of the blood, from ``spectramr_io``
(``first_pass``, ``perfusion_kinetics``). All data is SIMULATED."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import numpy as np

from spectramr.core.native_extension import extension_submodule

__all__ = ["TracerSeries", "tracer_series"]

_USER = "data.scanner_twin.tracer"


class TracerSeries(NamedTuple):
    #: The tissue maps of each image; the images before a bolus arrives share one.
    objects: tuple[Any, ...]
    #: ``cbf``, ``cbv``, ``mtt_s``, ``arrival_s`` on the cells of the maps, those the agent defines.
    truths: dict[str, Any]
    #: One value per image.
    courses: dict[str, np.ndarray]
    record: dict[str, Any]


def _bolus(maps: Any, row: Any, times_s: Sequence[float]) -> TracerSeries:
    library = extension_submodule(_USER, "first_pass", ("Bolus", "first_pass"))
    names = ("dose", "start_s", "weight_kg", "output_l_min", "shape", "scale_s")
    passed = library.first_pass(
        maps, times_s, library.Bolus(**{n: getattr(row, n) for n in names}), residue=row.residue,
        cbf=row.cbf, cbv=row.cbv, arrival_s=row.arrival_s, leakage=row.leakage,
        permeability=row.permeability,
    )  # fmt: skip
    return TracerSeries(
        passed.series,
        {n: getattr(passed, n) for n in ("cbf", "cbv", "mtt_s", "arrival_s")},
        {"times_s": np.asarray(times_s), "arterial_mmol_l": passed.arterial_mmol_l},
        passed.record,
    )


def _labelled(maps: Any, row: Any, times_s: Sequence[float]) -> TracerSeries:
    del times_s  # every excitation follows a label of its own
    library = extension_submodule(_USER, "perfusion_kinetics", ("Labelling", "asl_series"))
    labelling = library.Labelling(row.delays_s, row.label_s, row.labelling, row.efficiency)
    made = library.asl_series(maps, labelling, cbf=row.cbf, transit_s=row.arrival_s)
    return TracerSeries(
        tuple(one for both in made.pairs for one in both),
        {"cbf": made.cbf, "arrival_s": made.transit_s},
        {
            "times_s": np.repeat(np.asarray(row.delays_s), 2),
            "labelled": np.tile([0.0, 1.0], len(row.delays_s)),
        },
        made.record,
    )


#: ``agent.kind`` to ``(maps, agent, times_s) -> TracerSeries``.
_AGENTS: dict[str, Callable[[Any, Any, Sequence[float]], TracerSeries]] = {
    "bolus": _bolus,
    "labelled_blood": _labelled,
}


def tracer_series(maps: Any, agent: Any, times_s: Sequence[float]) -> TracerSeries:
    """``maps`` at each image of ``agent``, a block of ``data.scanner_twin.tracer``. ``times_s`` are those of
    the images of a bolus."""
    return _AGENTS[agent.kind](maps, agent, times_s)
