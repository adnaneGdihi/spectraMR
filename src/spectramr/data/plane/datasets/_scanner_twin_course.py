"""The ``course`` item: the tissue maps of one patient now and ``days`` later under a treatment.

``spectramr_io.patient_course`` grows the disease; the maps are the targets' grid. All data is
SIMULATED and predicts no patient. ``maps_before`` is an earlier visit, which the linear
extrapolation baseline and a network with ``reads_history`` read.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_course import course_kinds
from spectramr.config.schemas.data.scanner_twin_treatments import TREATMENTS, library_treatment
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._growth_grid import on_object_grid
from spectramr.data.plane.datasets._scanner_twin_course_diseases import disease_states
from spectramr.data.plane.datasets._scanner_twin_kinds import register_item_kind
from spectramr.data.plane.datasets._scanner_twin_targets import map_targets, pooled

__all__ = ["MAPS", "course_item", "course_visits", "draw_between"]

#: The order of the maps in ``maps_now`` and ``maps_later``.
MAPS = ("t1_ms", "t2_ms", "pd", "adc")


def draw_between(gen: torch.Generator, span: tuple[float, float]) -> float:
    return float(span[0] + (span[1] - span[0]) * torch.rand(1, generator=gen))


def course_visits(
    scanner: Any, settings: Any, *, patient_class: str, patient_seed: int, preset: str,
    volunteer: str | None, after: list[int], treatment: str,
) -> tuple[list[Any], list[float]]:  # fmt: skip
    """The object maps of one patient ``after`` so many days from the start of the course that
    ``settings`` (a ``ScannerTwinCourseSchema``) describes, and those days. ``treatment`` of a tumour
    begins after the first of them."""
    tumour = "tumour" in course_kinds(patient_class)
    maps = scanner.render(patient_class, patient_seed, volunteer, preset, disease=True)
    seeded = tumour and not bool(maps.lesion.any())
    start = settings.seed_start_day if seeded else 0.0
    days = (start, *(start + d for d in after))
    grower = scanner.generators.choose(patient_class, patient_seed) if tumour else None
    growth = {} if grower is None else grower.course_args(maps, patient_seed)
    config = scanner.config
    if config.course is not settings:
        config = config.model_copy(update={"course": settings})
    states = disease_states(
        config, patient_class, maps, days, seed=patient_seed, growth=growth,
        treatment=library_treatment(
            treatment if tumour else "none", days[1] + settings.treatment_start_days,
            settings.treatment_values,
        ),
    )  # fmt: skip
    if config.growth_grid_mm is not None:
        states = [on_object_grid(state, config.matrix) for state in states]
    return list(states), list(days)


@register_item_kind("course")
def course_item(
    scanner: Any, *, protocol: str, patient_class: str, preset: str, patient_seed: int,
    item_seed: int, coil_seed: int, volunteer: str | None = None,
) -> dict[str, Any]:  # fmt: skip
    """No scan is played: the maps at an earlier, the current and a later day."""
    del coil_seed
    settings = scanner.config.course
    anatomy, tumour = scanner.classes[patient_class][0], "tumour" in course_kinds(patient_class)
    gen = generator_from_seed(item_seed)
    now = draw_between(gen, settings.now_days)
    interval = draw_between(gen, settings.interval_days)
    pick = int(torch.randint(len(settings.treatments), (1,), generator=gen))
    # Only a tumour is treated.
    name = settings.treatments[pick] if tumour else "none"
    states, days = course_visits(
        scanner, settings, patient_class=patient_class, patient_seed=patient_seed, preset=preset,
        volunteer=volunteer, after=[round(now), round(now) + round(interval)], treatment=name,
    )  # fmt: skip

    targets = [map_targets(state, torch.ones((), device=state.pd.device)) for state in states]
    stacks = [torch.cat([t[key] for key in MAPS]) for t in targets]
    mask = torch.minimum(targets[1]["map_mask"], targets[2]["map_mask"])
    lesions = [pooled(s, s.lesion) for s in states]
    table = [
        {
            "TR_ms": row.tr_ms,
            "TE_ms": row.te_ms,
            "FA_deg": 90.0,
            "b_s_per_mm2": float(row.b_value),
        }
        for row in (scanner.config.protocols[p] for p in scanner.config.protocol_of[anatomy])
    ]
    return {
        # The network's five channels: the four maps and the lesion.
        "input": torch.cat([stacks[1], lesions[1]]),
        "target": torch.cat([stacks[2], lesions[2]]),
        "maps_before": stacks[0],
        "maps_now": stacks[1],
        "maps_later": stacks[2],
        "course_mask": mask,
        "lesion_before": lesions[0],
        "lesion_now": lesions[1],
        "lesion_later": lesions[2],
        "lesion_mask": lesions[2],
        "days_before": torch.tensor([days[1] - days[0]], dtype=torch.float32),
        "days": torch.tensor([days[2] - days[1]], dtype=torch.float32),
        "treatment": torch.tensor([TREATMENTS.index(name)], dtype=torch.int64),
        "acquisition_params": table,
        "scale": torch.ones(()),
    }
