"""What a simulated run writes about the options it used, for its ``provenance.json``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from spectramr.config.schemas.data.scanner_twin_coils import coil_count
from spectramr.config.schemas.data.scanner_twin_draw import drawn_values
from spectramr.config.schemas.data.scanner_twin_fat import is_pulse
from spectramr.config.schemas.data.scanner_twin_lines import ROWS
from spectramr.config.schemas.data.scanner_twin_options import (
    drop_options_left_off,
    options_set,
    stated,
)
from spectramr.config.schemas.data.scanner_twin_physiology import filling_of
from spectramr.config.schemas.data.scanner_twin_quantity import QUANTITIES
from spectramr.config.schemas.data.scanner_twin_task import degradations
from spectramr.config.schemas.data.scanner_twin_vessels import (
    SLAB_VESSELS_OF,
    slab_blood,
    slab_vessels,
)
from spectramr.core.heart_twin import CLASSES
from spectramr.data.plane.datasets._head_patients import head_facts
from spectramr.data.plane.datasets._labelled_patients import labelled_facts
from spectramr.data.plane.datasets._scanner_twin_blood import slab_record
from spectramr.data.plane.datasets._scanner_twin_cine import cine_facts
from spectramr.data.plane.datasets._scanner_twin_coil_maps import solver_files
from spectramr.data.plane.datasets._scanner_twin_connected_body import body_facts
from spectramr.data.plane.datasets._scanner_twin_csf import csf_record
from spectramr.data.plane.datasets._scanner_twin_dephasing import dephasing_facts
from spectramr.data.plane.datasets._scanner_twin_diffusion import fibre_facts
from spectramr.data.plane.datasets._scanner_twin_disease import patient_facts
from spectramr.data.plane.datasets._scanner_twin_draws import drawn_view
from spectramr.data.plane.datasets._scanner_twin_fat_lines import fat_line_facts
from spectramr.data.plane.datasets._scanner_twin_faults import record_facts
from spectramr.data.plane.datasets._scanner_twin_flow_field import field_record
from spectramr.data.plane.datasets._scanner_twin_ids import item_seeds_of
from spectramr.data.plane.datasets._scanner_twin_implants import implant_facts
from spectramr.data.plane.datasets._scanner_twin_magnetic import magnetic_facts
from spectramr.data.plane.datasets._scanner_twin_published import published_facts
from spectramr.data.plane.datasets._scanner_twin_receive import receiver_facts
from spectramr.data.plane.datasets._scanner_twin_rodent import rodent_facts
from spectramr.data.plane.datasets._scanner_twin_spin import spin_facts
from spectramr.data.plane.datasets._scanner_twin_tissue import adc_quantity
from spectramr.data.plane.datasets._scanner_twin_tracer import tracer_facts

__all__ = ["draw_facts", "evaluation_scans", "fat_facts", "optional_facts", "spoiled_facts"]


def evaluation_scans(dataset: Any) -> tuple[list[tuple], list[tuple]]:
    """``(lines, views)`` of a fixed set: per item its scans, and the view of the scanner and
    drawn values they were made with."""
    lines, views = [], []
    for i, (c, patient) in enumerate(dataset.rows):
        cell, seed = dataset.cells[c], dataset.item_seed(0, i)
        seeds = item_seeds_of(dataset, cell, patient, seed)
        view, drawn = drawn_view(
            dataset.scanner, cell.patient_class, cell.preset, seeds["draw_seed"], seeds["coil_seed"],
            seeds["patient_seed"],
        )  # fmt: skip
        lines.append(
            (cell.anatomy, i, view.plays(cell.anatomy, cell.protocol, cell.preset, seed)[1])
        )
        views.append(
            (
                view,
                drawn
                | slab_record(dataset.config, cell.anatomy, seeds["patient_seed"])
                | csf_record(dataset.config, seeds["patient_seed"])
                | cine_facts(dataset.config, cell.protocol, lines[-1][2]),
            )
        )
    return lines, views


def draw_facts(config: Any, views: dict[str, list[tuple[Any, dict]]]) -> dict[str, Any]:
    """The ranges of the run and what the items of the evaluation sets drew from them; empty when
    nothing is drawn. ``protocols`` above hold the nominal timing."""
    facts = _blood_facts(config, views)
    if config.phase_contrast is not None and config.phase_contrast.csf is not None:
        facts["csf"] = {k: [drawn["csf"] for _, drawn in v] for k, v in views.items()}
    facts |= field_record(config)
    if config.cine is not None:
        facts["cine_beats"] = {k: [drawn["cine"] for _, drawn in v] for k, v in views.items()}
    if not (keys := drawn_values(config)):
        return facts
    ranges: dict[str, Any] = {}
    for name, row in config.protocols.items():
        if row.draw is not None:
            ranges[f"protocols.{name}"] = row.draw.model_dump(mode="json", exclude_none=True)
    for name, scanner in config.scanners.items():
        if scanner.draw is not None:
            ranges[f"scanners.{name}"] = scanner.draw.model_dump(mode="json", exclude_none=True)
        if scanner.coils.redraw != "run":
            ranges[f"scanners.{name}.coils"] = scanner.coils.model_dump(
                mode="json", include={"redraw", "vary", "high_field_kind"}, exclude_none=True
            )
    if config.patients_draw is not None:
        ranges["patients_draw"] = {
            k: v for k, v in stated(config.patients_draw).items() if v is not None
        }
    if config.saturation is not None and (row := config.saturation.draw) is not None:
        ranges["saturation"] = row.model_dump(mode="json", exclude_none=True)
    items = {split: [drawn for _, drawn in rows] for split, rows in views.items()}
    return facts | {"draws": {"keys": keys, "ranges": ranges, "evaluation_items": items}}


#: The fields of either block of moving blood that a patient draws from.
_DRAWN_BLOOD = ("speed_scale", "speeds", "jet", "vessel_physics")


def _blood_facts(config: Any, views: dict[str, list[tuple[Any, dict]]]) -> dict[str, Any]:
    """The vessels, speeds and stenosis of the slab of each evaluation item; empty where no blood
    flows in one."""
    if (row := slab_blood(config)) is None:
        return {}
    anatomies = {p.split("/")[0] for p in config.patients}
    return {
        "slab_blood": {
            "ranges": {k: v for k, v in stated(row).items() if k in _DRAWN_BLOOD},
            "speeds_are": "ASSUMPTIONS of spectramr_io.vessel_flow",
            "vessels": {a: list(slab_vessels(row, SLAB_VESSELS_OF)[a]) for a in sorted(anatomies)},
            "evaluation_items": {k: [drawn["blood"] for _, drawn in v] for k, v in views.items()},
        }
    }


def spoiled_facts(protocols: Mapping[str, Any]) -> dict[str, Any]:
    """The protocols scanned as if nothing transverse were left at an excitation, if any."""
    names = [name for name, row in protocols.items() if row.ideal_spoiling]
    is_ = "ASSUMPTION: no transverse magnetisation is left at an excitation"
    return {"ideal_spoiling": {"protocols": names, "is": is_}} if names else {}


def fat_facts(protocols: Mapping[str, Any]) -> dict[str, Any]:
    """The fat pulse of each protocol that plays one; a share leaves no entry."""
    pulses = {
        name: row.fat_suppression.model_dump(mode="json")
        for name, row in protocols.items()
        if is_pulse(row)
    }
    return {"fat_pulse": pulses} if pulses else {}


def optional_facts(
    config: Any, scanner: Any, people: Mapping[str, tuple[int, str]] | None = None
) -> dict[str, Any]:
    """One entry per option in use; an option left off leaves no entry. ``people``: one patient of each
    class that is read from files."""
    record: dict[str, Any] = (
        patient_facts(config)
        | ({"rodent": rodent_facts(config.rodent)} if config.rodent is not None else {})
        | labelled_facts(config)
        | head_facts(config)
        | body_facts(config)
        | magnetic_facts(config)
        | implant_facts(config)
        | published_facts(config)
        | fibre_facts(config)
        | dephasing_facts(config, scanner, people)
        | spoiled_facts(config.protocols)
        | fat_facts(config.protocols)
        | spin_facts(config)
        | tracer_facts(config)
        | receiver_facts(config)
        | record_facts(config)
    )
    if config.corrects is not None:
        record["corrects"] = list(config.corrects)
        record["degradations"] = {n: degradations(config, s) for n, s in config.scanners.items()}
        poses = {
            n: s.errors.motion.reference_pose
            for n, s in config.scanners.items()
            if s.errors and s.errors.motion
        }
        if poses:
            record["target_pose"] = poses
    if (course := config.course) is not None and options_set(course, "late_option"):
        record["course"] = stated(course)
    if config.phase_contrast is not None:
        record["phase_contrast"] = {
            **stated(config.phase_contrast),
            **scanner.encoding._asdict(),
            "speeds_are": "ASSUMPTIONS of spectramr_io.vessel_flow",
        }
    if config.cine is not None:
        record["cine"] = {**stated(config.cine), "classes": list(CLASSES)}
    if (body := config.physiology) is not None and body.heartbeat:
        record["heartbeat"] = {"filling": filling_of(config), "target_phase": body.target_phase}
    if config.heart_function is not None:
        record["heart_function"] = {k: stated(v) for k, v in config.heart_function.items()}
    if config.functional is not None:
        record["functional"] = {
            **stated(config.functional),
            "sizes": "ASSUMPTIONS of spectramr_io.functional_series; those named published are measured",
            "r2_prime": config.r2_prime or "published",
        }
        if config.patient_field is None:
            record["functional"]["head_field"] = (
                "UPPER ESTIMATE: the whole off-resonance map moves with the head, the magnet's part "
                "too; patient_field: tissue moves that of the tissue alone"
            )
    if config.saturation is not None:
        block = config.saturation.model_dump(mode="json")
        drop_options_left_off(config.saturation, block)
        block.pop("draw", None)  # its ranges are in ``draws``
        record["saturation"] = {
            **block,
            "pool_values": "spectramr_io.tissue_pools.pool_table: measured, derived and ASSUMPTIONS",
        }
    if (row := config.quantity) is not None:
        values = f"spectramr_io.{QUANTITIES[row.scan.kind].table}: measured, derived and ASSUMPTIONS"
        record["quantity"] = {**stated(row), "values": values}
    if (quantity := adc_quantity(config)) is not None:
        record["adc_quantity"] = quantity
        record["ivim"] = (v := config.ivim) and stated(v)
        record["diffusion_tensor"] = config.diffusion_tensor
    if config.phase_encode_axis != ROWS:
        record["phase_encode_axis"] = config.phase_encode_axis
        record["seq_axes"] = "x of a .seq file is y of the patient, and y is x"
    for mark, entry in {"reception": "reception", "sequence": "sequence_options"}.items():
        rows = {name: options_set(row, mark) for name, row in config.protocols.items()}
        if found := {name: row for name, row in rows.items() if row}:
            record[entry] = found
    heads = {n: s.head_offset_mm for n, s in config.scanners.items() if s.head_offset_mm}
    if heads:
        record["head_offset_mm"] = {n: {k: list(v) for k, v in h.items()} for n, h in heads.items()}
    if any(s.n_coils for s in config.scanners.values()):
        record["coils"] = {
            "channels": config.n_coils,
            "scanners": {name: coil_count(config, name) for name in config.scanners},
        }
    if files := solver_files(config):
        record["solver_maps"] = files
    record |= fat_line_facts(config)
    if config.contrast_sets is not None:
        record["contrast_sets"] = config.contrast_sets.model_dump(mode="json")
    if config.growth_grid_mm is not None:
        record["growth_grid_mm"] = config.growth_grid_mm
    if config.generators:
        record["generators"] = scanner.generators.record()
    elif scanner.measured is not None:
        record["tumour_growth"] = scanner.generators.default.record()
    if (target := config.target_protocol) is not None:
        after = {"contrast_minutes", "contrast_dose_mmol_kg"}
        row = config.protocols[target].model_dump(include=after)
        record["target_protocol"] = {"name": target, **row}
    if config.target_scan is not None:
        record["target_scan"] = config.target_scan.model_dump(mode="json")
    if scanner.measured is not None and (files := scanner.measured.layout.record()):
        record["measured_layout"] = files
    if scanner.scans is not None:
        record["scanned_objects"] = scanner.scans.record()
    return record
