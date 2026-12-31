"""Which patient, person and coils a simulated item has: one rule for the datasets and for
whatever else scans their patients."""

from __future__ import annotations

import re
from typing import Any

from spectramr.config.schemas.data.scanner_twin_kinds import ITEM_KINDS
from spectramr.core.seed_streams import SeedStream
from spectramr.core.seeding import SeedPlan
from spectramr.data.plane.datasets._head_patients import HEAD_CLASSES
from spectramr.data.plane.datasets._labelled_patients import LABELLED_CLASSES
from spectramr.data.plane.datasets._measured_patients import MEASURED_CLASSES
from spectramr.data.plane.datasets._scanned_patients import SCAN_CLASSES
from spectramr.data.plane.datasets._twin_generators import derived_seed

__all__ = [
    "coil_seed_of",
    "first_volunteers",
    "item_seeds_of",
    "patient_of",
    "patient_seed_of",
    "subject_in",
    "subject_of",
    "volunteer_of",
]

#: The item index range the coils of the presets are drawn from.
_COIL_ITEMS = 3 << 32


def patient_seed_of(plan: SeedPlan, split: str, patient_class: str, index: int) -> int:
    """The seed of patient ``index`` of a set, whoever scans it."""
    return plan.stream_bits(SeedStream.SCANNER_TWIN_PATIENT, split, patient_class, index, bits=62)


def volunteer_of(
    scanner: Any, plan: SeedPlan, split: str, patient_class: str, index: int
) -> str | None:
    """The person behind patient ``index`` of a class read from files; each belongs to one
    set."""
    if patient_class in SCAN_CLASSES:
        return scanner.scans.volunteer(patient_class, split, plan, index)
    blocks = {"measured": MEASURED_CLASSES, "labelled": LABELLED_CLASSES, "head": HEAD_CLASSES}
    lists = {name: block for block, names in blocks.items() for name in names}
    if patient_class not in lists:
        return None
    people = getattr(getattr(scanner.config, lists[patient_class]), split)
    return people[index % len(people)]


def first_volunteers(dataset: Any) -> dict[str, tuple[int, str]]:
    """``(patient seed, person)`` of the first patient of each class of ``dataset`` read from files."""
    first = {name: dataset.volunteer(name, 0) for name in dataset.scanner.classes}
    return {name: (dataset.patient_seed(name, 0), who) for name, who in first.items() if who}


def coil_seed_of(
    plan: SeedPlan, config: Any, preset: str, *, patient_seed: int | None = None,
    item_seed: int | None = None,
) -> int:  # fmt: skip
    """The seed of the preset's coils: one per run, or, as ``coils.redraw`` says, one per patient or
    item. Both of these seeds differ between the sets, so no other set has training's coils."""
    if (redraw := config.scanners[preset].coils.redraw) != "run":
        seed = {"patient": patient_seed, "item": item_seed}[redraw]
        if seed is None:
            raise ValueError(f"scanner_twin.scanners.{preset}.coils.redraw {redraw} needs its seed")
        return derived_seed(seed, f"coils:{preset}")
    return plan.stream_bits(
        SeedStream.SCANNER_TWIN_CONDITION,
        0,
        _COIL_ITEMS + list(config.scanners).index(preset),
        bits=62,
    )


def item_seeds_of(dataset: Any, cell: Any, patient: int, item_seed: int) -> dict[str, int]:
    """The seeds of one item of ``dataset``. ``draw_seed`` is what the ranges are drawn from: the
    item, or in the evaluation sets of a one-protocol kind the patient, whose scans (the two of an
    ADC) then share slice, severity, scanner and coils."""
    patient_seed = dataset.patient_seed(cell.patient_class, patient)
    shared = dataset.split != "train" and ITEM_KINDS[dataset.config.item].per_protocol
    draw_seed = patient_seed if shared else item_seed
    return {
        "patient_seed": patient_seed,
        "item_seed": item_seed,
        "draw_seed": draw_seed,
        "coil_seed": coil_seed_of(
            dataset.plan, dataset.config, cell.preset,
            patient_seed=patient_seed, item_seed=draw_seed,
        ),
    }  # fmt: skip


def subject_of(split: str, patient_class: str, index: int) -> str:
    """An item's ``subject_id``; :func:`patient_of` and :func:`subject_in` read it back."""
    return f"sim-{split}-{patient_class.replace('/', '.')}-{index}"


def subject_in(case_id: str, split: str) -> str | None:
    """The ``subject_id`` of ``split`` inside a case id, which adds a protocol and a slice."""
    found = re.search(rf"sim-{split}-[^/]+?-\d+(?=[-/]|$)", case_id)
    return found.group(0) if found else None


def patient_of(subject_id: str) -> tuple[str, str, int]:
    """``(split, patient class, index)`` of an item's ``subject_id``."""
    _, split, rest = subject_id.split("-", 2)
    name, _, index = rest.rpartition("-")
    return split, name.replace(".", "/"), int(index)
