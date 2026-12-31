"""The kinds of item the scanner twin serves (``data.scanner_twin.item``), one registered builder
each. All data is SIMULATED.

A builder takes the :class:`TwinScanner` and the item's seeds and returns the batch keys. To add a
kind: give it a row in the schema's ``scanner_twin_kinds.ITEM_KINDS``, register its builder in a
module of its own and import that module in ``scanner_twin.py``. The scanner gives a builder ``render`` (the tissue maps),
``plays`` (noise seed and lines per protocol), ``condition`` (field errors and coils, shared by the
item's scans), ``acquire`` (one protocol, sampled and full) and ``visibility``.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

import torch

from spectramr.config.schemas.data import scanner_twin_kinds as schema
from spectramr.config.schemas.data.scanner_twin_tissue import asl_pairs
from spectramr.data.normalization.image_math import percentile_scale
from spectramr.data.plane.datasets._scanner_twin_body import at_gate
from spectramr.data.plane.datasets._scanner_twin_contrast_sets import with_absent_contrasts
from spectramr.data.plane.datasets._scanner_twin_contrasts import acquire_all
from spectramr.data.plane.datasets._scanner_twin_faults import PER_SCAN, scan_record
from spectramr.data.plane.datasets._scanner_twin_place import placed
from spectramr.data.plane.datasets._scanner_twin_reception import one_set_of_maps, served_target
from spectramr.data.plane.datasets._scanner_twin_sequences import prepare_sequences
from spectramr.data.plane.datasets._scanner_twin_shared import SharedScan, shared_scan
from spectramr.data.plane.datasets._scanner_twin_target_scan import target_scan_image
from spectramr.data.plane.datasets._scanner_twin_targets import (
    acquisition_vector,
    map_targets,
    pooled,
    unshaded,
    visibility,
)
from spectramr.data.plane.datasets._scanner_twin_tissue import adc_quantity
from spectramr.data.plane.datasets._scanner_twin_truth import (
    correction_truth,
    error_truth,
)

__all__ = ["HEADROOM", "ITEM_BUILDERS", "ItemKind", "item_kind", "register_item_kind"]

#: The item's scale over the zero-filled maximum: keeps targets in [0, 1] (largest target/input
#: maximum over 110 scans: 1.30) without reading the target.
HEADROOM = 1.5


class ItemKind(NamedTuple):
    #: ``build(scanner, *, protocol, patient_class, preset, patient_seed, item_seed, coil_seed,
    #: volunteer=None)``.
    build: Callable[..., dict[str, Any]]
    #: Makes the ``TwinScanner`` that plays this kind from the config; None: ``TwinScanner``.
    scanner: Callable[..., Any] | None = None

    def scanner_of(self, config: Any) -> Any:
        """The scanner class of ``config``; None: ``TwinScanner``. A kind with several registers a function."""
        chosen = self.scanner
        return chosen if chosen is None or isinstance(chosen, type) else chosen(config)


ITEM_BUILDERS: dict[str, ItemKind] = {}


def register_item_kind(
    name: str, *, scanner: Callable[..., Any] | None = None
) -> Callable[[Callable], Callable]:
    """Registers the decorated builder as the kind ``name`` of the schema's table; a second one of
    that name is refused."""

    def add(build: Callable) -> Callable:
        if name not in schema.ITEM_KINDS:
            raise ValueError(f"scanner_twin item kind {name!r} has no row in ITEM_KINDS")
        if name in ITEM_BUILDERS:
            raise ValueError(f"scanner_twin item kind {name!r} is registered twice")
        ITEM_BUILDERS[name] = ItemKind(build, scanner)
        return build

    return add


def item_kind(name: str) -> ItemKind:
    if name not in ITEM_BUILDERS:
        raise ValueError(f"scanner_twin.item {name!r} is not one of {sorted(ITEM_BUILDERS)}")
    return ITEM_BUILDERS[name]


@register_item_kind("scan")
def scan_item(
    scanner: Any, *, protocol: str, patient_class: str, preset: str, patient_seed: int,
    item_seed: int, coil_seed: int, volunteer: str | None = None,
) -> dict[str, Any]:  # fmt: skip
    """One protocol of one patient."""
    anatomy = scanner.classes[patient_class][0]
    gen, plays = scanner.plays(anatomy, protocol, preset, item_seed)
    [(_, noise_seed, lines)] = plays

    def simulate() -> SharedScan:
        maps = scanner.render(patient_class, patient_seed, volunteer, preset)
        row = scanner.config.protocols[protocol]
        maps = at_gate(scanner.config, anatomy, row, maps, noise_seed, scanner.lesions.redraw)
        maps = placed(scanner.config.scanners[preset], maps, noise_seed)
        ahead = partial(prepare_sequences, scanner, anatomy, plays, maps.slice_mm, preset)
        condition = scanner.condition(gen, maps, preset, anatomy, coil_seed, ahead)
        scan = scanner.acquire(anatomy, protocol, maps, condition, lines, noise_seed)
        truth = correction_truth(scanner.config, condition, maps)
        if scanner.config.scan_record:
            truth |= error_truth(condition, maps)
            truth |= scan_record(scanner.config, anatomy, [protocol], condition, maps, [scan])
        if scanner.config.target_scan is not None:
            truth["target"] = target_scan_image(
                scanner, protocol, patient_class=patient_class, preset=preset,
                patient_seed=patient_seed, noise_seed=noise_seed, coil_seed=coil_seed,
            )  # fmt: skip
        return SharedScan(maps, condition.field_t, scan, truth)

    key = ("scan", protocol, patient_class, preset, patient_seed, item_seed, coil_seed, volunteer)
    maps, field_t, scan, truth = shared_scan(scanner.config, key, simulate)
    image = scan.combine(scan.measured)
    pair = scanner.config.target_scan
    if pair is not None:
        scale = percentile_scale(image, pair.intensity_quantile)
    elif (spec := scanner.input_scale) is None:
        scale = HEADROOM * image.amax()
    else:
        scale = spec.compute_scale(scan.measured, reference="input")
    if pair is not None:
        target = truth["target"] / percentile_scale(truth["target"], pair.intensity_quantile)
    else:
        row, coils = scanner.config.protocols[protocol], scanner.config.scanners[preset].coils
        target = served_target(scanner.config, row, coils, scan, noise_seed)
        if scanner.serves_kspace:
            image = scan.measured
        else:
            target = scan.combine(target)
            if scanner.config.scanners[preset].target_receive == "uniform":
                target = unshaded(target, scan.shading)
        target = target / scale
    return {
        **truth,
        "input": image / scale,
        "target": target,
        "lesion_cnr": visibility(maps, scan.resolved(), scan.noise_std),
        "measured_kspace": scan.measured / scale,
        "mask": scan.mask,
        "sensitivity_complex": scan.coils,
        "lesion_mask": pooled(maps, maps.lesion),
        "acquisition_vector": acquisition_vector(
            [scan], maps, field_t, scale, scan.measured.shape[-1]
        ),
        "b_values": torch.tensor(scan.b_value, dtype=torch.float32),
        "scale": scale,
    }


def acquisition_row(protocol: Any, timing: Any, b_value: float) -> dict[str, Any]:
    """What the signal of a scan depends on, for the models that compute it."""
    row = {
        "TR_ms": timing.tr_ms,
        "TE_ms": timing.te_ms,
        "FA_deg": timing.flip_deg,
        "b_s_per_mm2": b_value,
    }
    if protocol.asl is not None:
        row["asl"] = protocol.asl
    if protocol.contrast_minutes is not None:
        row["minutes"] = protocol.contrast_minutes
        row["contrast_dose_mmol_kg"] = protocol.contrast_dose_mmol_kg
    if not protocol.closed_form:
        row |= {"TI_ms": timing.ti_ms, "family": protocol.file or protocol.family}
    if protocol.averaged:  # one key per batch
        row["averages"] = protocol.averages
    return row


@register_item_kind("session")
def session_item(
    scanner: Any, *, protocol: str, patient_class: str, preset: str, patient_seed: int,
    item_seed: int, coil_seed: int, volunteer: str | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Every protocol of the anatomy on one patient, on one intensity scale, with the maps.

    A scale per contrast would erase the ratios that identify T1 and T2. The contrasts share
    the coils and the field errors; each has its own noise and sampled lines. The scan of
    ``target_protocol`` is the target alone: nothing served as input, its scale included, is
    computed from it.
    """
    anatomy = scanner.classes[patient_class][0]
    maps = scanner.render(patient_class, patient_seed, volunteer, preset)
    gen, plays = scanner.plays(anatomy, protocol, preset, item_seed)
    maps = placed(scanner.config.scanners[preset], maps, plays[0][1])
    ahead = partial(prepare_sequences, scanner, anatomy, plays, maps.slice_mm, preset)
    condition = scanner.condition(gen, maps, preset, anatomy, coil_seed, ahead)
    coils = scanner.config.scanners[preset].coils
    scans = one_set_of_maps(coils, acquire_all(scanner, anatomy, maps, condition, plays))
    targets = [
        served_target(scanner.config, scanner.config.protocols[name], coils, scan, noise)
        for (name, noise, _), scan in zip(plays, scans, strict=True)
    ]
    rows = zip(plays, scans, strict=True)
    table = [
        acquisition_row(scanner.config.protocols[name], scan.timing, scan.b_value)
        for (name, *_), scan in rows
    ]
    extra: dict[str, Any] = {}
    about: dict[str, Any] = {}
    if scanner.config.scan_record:
        names = [play[0] for play in plays]
        extra |= scan_record(scanner.config, anatomy, names, condition, maps, scans)
    held: list[Any] = []
    if (name := scanner.config.target_protocol) is not None:
        at = [play[0] for play in plays].index(name)
        held, extra["target_acquisition_params"] = [scans.pop(at)], table.pop(at)
        held_target = targets.pop(at)
        kept = [i for i in range(len(plays)) if i != at]
        extra |= {key: extra[key][kept] for key in PER_SCAN if key in extra}
        extra["b_values"] = torch.tensor(held[0].b_value, dtype=torch.float32)
    observed = torch.cat([s.combine(s.measured) for s in scans])
    scale = HEADROOM * observed.amax()
    rows = zip(scans, targets, strict=True)
    reference = torch.cat([s.combine(target) for s, target in rows]) / scale
    if (pair := asl_pairs(scanner.config, anatomy)) is not None:
        names = [name for name, _, _ in plays]
        control, label = (names.index(n) for n in pair)
        # Noise-free, so it is the difference the label makes and nothing else.
        clean = [scans[at].combine(scans[at].reference) / scale for at in (control, label)]
        extra["perfusion"] = clean[0] - clean[1]
    if (quantity := adc_quantity(scanner.config)) is not None:
        about["adc_quantity"] = quantity
    item = {
        **extra,
        "input": observed / scale,
        "target": held[0].combine(held_target) / scale if held else reference,
        "observed_contrasts": observed / scale,
        "reference_contrasts": reference,
        "contrast_kspace": torch.stack([s.measured for s in scans]) / scale,
        "contrast_mask": torch.cat([s.mask for s in scans]),
        "sensitivity_complex": scans[0].coils,
        "acquisition_params": table,
        "acquisition_vector": acquisition_vector(
            scans, maps, condition.field_t, scale, scans[0].measured.shape[-1]
        ),
        **map_targets(maps, scale, scans[0].shading),
        **error_truth(condition, maps),
        "lesion_cnr": visibility(
            maps, torch.cat([s.resolved() for s in held or scans]), scans[0].noise_std
        ),
        "lesion_mask": pooled(maps, maps.lesion),
        "scale": scale,
        "metadata": about,
    }
    return with_absent_contrasts(scanner, anatomy, item, plays, maps, condition, acquisition_row)
