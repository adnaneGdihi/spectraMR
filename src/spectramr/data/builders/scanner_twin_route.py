"""The creator of the ``scanner_twin`` route: simulated patients, no manifest, no files."""

from __future__ import annotations

import hashlib
import json
import logging
from importlib.metadata import version
from typing import Any, cast

from spectramr.config.schemas.data.scanner_twin_heldout import reported_config, trained_config
from spectramr.config.schemas.data.scanner_twin_kinds import ITEM_KINDS
from spectramr.config.schemas.data.scanner_twin_options import stated
from spectramr.core.metrics.lesion_visibility import VISIBLE_CNR
from spectramr.core.native_extension import extension_identity
from spectramr.core.seeding import SeedPlan
from spectramr.data.plane.datasets._scanner_twin_limits import within_limits
from spectramr.data.plane.datasets._scanner_twin_shared import shared_scan
from spectramr.data.plane_spec.chain_classes import PLANE
from spectramr.data.plane_spec.scanner_twin_options import ROUTE, require_twin_served
from spectramr.data.plane_spec.scanner_twin_scale import input_scale_of, scale_record
from spectramr.data.plane_spec.scanner_twin_velocity import velocity_encoding
from spectramr.data.splits.split_guard import assert_disjoint_subjects

logger = logging.getLogger(__name__)

__all__ = ["scanner_twin_datasets"]


def scanner_twin_datasets(config: Any, plan: SeedPlan) -> tuple[Any, Any]:
    """``(train, probe)``, or ``(train, held-out)`` for the test pass's copy of the config.

    All three patient sets are checked disjoint here: the director's guard sees only the two
    it is handed.
    """
    require_twin_served(config)
    declared = config.scanner_twin
    twin, reported = trained_config(declared), reported_config(declared)
    # The dataset module imports the plane, which needs the native extension at import.
    make = cast(Any, PLANE.dataset("TwinScanner")).for_item
    kspace = config.domain.output.serves_kspace
    uniform = any(s.target_receive == "uniform" for s in declared.scanners.values())
    if kspace and uniform and declared.item == "scan":
        raise ValueError("scanners.*.target_receive: uniform needs data.domain.output: image")
    scanner = make(twin, serves_kspace=kspace)
    # Its own scanner, so that a held-out preset shares no kept state with the training scans.
    last = make(reported, serves_kspace=kspace) if declared.heldout_scanners else scanner
    scanner.input_scale = last.input_scale = input_scale_of(config)
    if encoding := velocity_encoding(config):
        scanner.encoding = last.encoding = encoding
    fixed = PLANE.dataset("ScannerTwinFixedDataset")
    probe = fixed(twin, scanner, plan, "probe", twin.probe_patients)
    heldout = fixed(
        reported, last, plan, "heldout", twin.heldout_patients, first_cells=len(probe.cells)
    )

    sequences, slice_mm = {}, {}
    for cell in heldout.cells:
        # One render per class refuses a pathology the grid cannot resolve before any step runs.
        maps = last.render(
            cell.patient_class,
            probe.patient_seed(cell.patient_class, 0),
            probe.volunteer(cell.patient_class, 0),
            cell.preset,
        )
        slice_mm[cell.anatomy] = maps.slice_mm
        for protocol in twin.protocol_of[cell.anatomy]:
            sequences[(cell.anatomy, protocol)] = scanner.full_sequence(
                cell.anatomy, protocol, maps.slice_mm
            )
            if twin.protocols[protocol].b_value > 0 and not maps.adc_known:
                raise ValueError(
                    f"scanner_twin.protocol_of: {protocol!r} is diffusion weighted, and no ADC "
                    f"is sourced for {cell.anatomy!r}."
                )
    limits = {k: within_limits(scanner, *k, slice_mm[k[0]]) for k in sequences}
    parts = {name: ds.digest_part() for name, ds in (("probe", probe), ("heldout", heldout))}
    state = {
        "config": stated(declared),
        "sets": {name: part[0] for name, part in parts.items()},
        "sequences": {"/".join(k): seq.md5 for k, (_, seq) in sequences.items()},
        "spectramr_io": version("spectramr-io"),
        "spectramr_io_build": extension_identity(),
    }
    if scanner.input_scale is not None:
        state["input_scale"] = scale_record(config)
    if encoding:
        state["velocity_encoding"] = encoding._asdict()
    evaluation = {
        "digest": hashlib.blake2b(
            json.dumps(state, sort_keys=True).encode(), digest_size=32
        ).hexdigest(),
        "set_digests": state["sets"],
        "spectramr_io_build": state["spectramr_io_build"],
        "input_scale": scale_record(config),
        "sequences": sequences,
        "slice_mm": slice_mm,
        "limits": limits,
        "measure_visibility": lambda: shared_scan(
            twin, ("visibility",), lambda: _visibility(twin, scanner, probe)
        ),
        "lines": {name: part[1] for name, part in parts.items()},
        "views": {name: part[2] for name, part in parts.items()},
        "heldout_cells": heldout.cells[len(probe.cells) :],
        "heldout_scanners": {k: reported.scanners[k] for k in declared.heldout_scanners},
    }
    if declared.drawn_side:  # the second kind of item_mix: no schedule, no evaluation of its own
        train = PLANE.dataset("ScannerTwinDrawnDataset")(twin, scanner, plan)
    else:
        train = PLANE.dataset("ScannerTwinTrainDataset")(twin, scanner, plan, evaluation)
    assert_disjoint_subjects(
        {
            "train": train.split_records(),
            "val": probe.split_records(),
            "test": heldout.split_records(),
        },
        dataset=ROUTE,
    )
    logger.info(
        "[%s] SIMULATED patients %s; protocols %s; %d cells, %d probe and %d held-out items; "
        "scanners trained on %s, held out %s",
        ROUTE, list(scanner.classes), sorted({k[1] for k in sequences}), len(probe.cells),
        len(probe), len(heldout), list(twin.scanners), declared.heldout_scanners,
    )  # fmt: skip
    return train, heldout if declared.held_out_as_validation else probe


def _visibility(twin: Any, scanner: Any, probe: Any) -> dict[str, dict[str, float]]:
    """The contrast-to-noise ratios of the first probe patient of each class, at each field; empty
    where the item kind measures none."""
    presets = {scanner.field_t(name): name for name in reversed(twin.scanners)}
    measured = ITEM_KINDS[twin.item].visibility
    found = {}
    for name in scanner.classes:
        for field_t, preset in sorted(presets.items()):
            key = name if len(presets) == 1 else f"{name} at {field_t:g} T"
            if not measured:
                found[key] = {}
                continue
            maps = scanner.render(
                name, probe.patient_seed(name, 0), probe.volunteer(name, 0), preset
            )
            found[key] = scanner.visibility(name, maps)
    _require_a_contrast_that_shows_it(twin, found)
    return found


def _require_a_contrast_that_shows_it(twin: Any, visibility: dict[str, dict[str, float]]) -> None:
    """Log which contrasts show each pathology; refuse a session none of whose contrasts does.

    A single scan that hides its lesion is a real situation and is served: its rows carry the
    contrast-to-noise ratio, so a score on it can be read as such. With scanners of several fields, a
    session is refused when it hides the pathology at every one of them, unless ``hidden_lesions``
    asks for a report.
    """
    hidden: dict[str, bool] = {}
    for name, cnr in visibility.items():
        if not cnr:
            continue
        shown = [p for p, v in cnr.items() if abs(v) >= VISIBLE_CNR]
        logger.info("[%s] %s shows on %s; contrast-to-noise %s", ROUTE, name, shown or "nothing",
                    {p: round(v, 1) for p, v in cnr.items()})  # fmt: skip
        patient_class = name.split(" at ")[0]
        hidden[patient_class] = hidden.get(patient_class, True) and not shown
    if twin.item != "scan" and (never := [k for k, v in hidden.items() if v]):
        why = (
            f"scanner_twin.protocol_of: no contrast of a session shows {', '.join(map(repr, never))} "
            f"(contrast-to-noise {visibility}, visible from {VISIBLE_CNR})"
        )
        if twin.hidden_lesions == "refuse":
            raise ValueError(
                f"{why}: add one that does, leave the pathology out, or set hidden_lesions: report."
            )
        logger.warning("[%s] served all the same: %s", ROUTE, why)
