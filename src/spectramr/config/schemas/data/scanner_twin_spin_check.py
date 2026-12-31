"""What ``data.scanner_twin.spin_physics`` cannot be played beside. ``spectramr_io.spin_play.refuse`` owns
the refusals of a play; each is named here with the setting that causes it, when a config is loaded."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from spectramr.config.schemas.data.scanner_twin_connected_body import BODY_CLASSES
from spectramr.config.schemas.data.scanner_twin_draw_patient import (
    class_row,
    class_spec,
    drawn_fields,
)
from spectramr.config.schemas.data.scanner_twin_families import is_multislice
from spectramr.config.schemas.data.scanner_twin_fat import is_pulse
from spectramr.config.schemas.data.scanner_twin_grid import fov_of
from spectramr.config.schemas.data.scanner_twin_saturation_vary import check_pool_values
from spectramr.config.schemas.data.scanner_twin_tissue import GIVEN
from spectramr.core.blood_tables import blood_table
from spectramr.core.native_extension import extension_submodule
from spectramr.core.spin_physics import label_of, pools_for

__all__ = ["check_spin_physics"]

_KEY = "scanner_twin.spin_physics"
#: Five standard deviations of a drawn turn then stay below the 10 degrees a path may turn.
_MOST_TURN_DEG = 2.0
#: Inserted lesions whose exchange with bound protons nobody has measured.
_NO_EXCHANGE = ("haemorrhage_", "haemosiderin", "microbleed", "calcification")


def _of_scanners(config: Any, moves: bool, exchanges: bool) -> Iterator[tuple[str, bool]]:
    for name, scanner in config.scanners.items():
        errors, key = scanner.errors, f"scanners.{name}"
        yield f"{key}.concomitant", scanner.concomitant
        if errors is None:
            continue
        yield f"{key}.errors.gradient_nonlinearity", errors.gradient_nonlinearity is not None
        late = any(errors.gradient_delay_us) or bool(errors.eddy)
        what = "blood or a patient that moves" if moves else "pools that exchange"
        yield (
            f"{key}.errors.gradient_delay_us or eddy with {what}",
            late and (moves or exchanges),
        )
        follow = config.spin_physics.follow_motion
        yield f"{key}.errors.motion without follow_motion", errors.motion is not None and not follow


def _refused(config: Any) -> Iterator[tuple[str, bool]]:
    """``(setting, whether it is on)`` of all that is not served beside the block."""
    row = config.spin_physics
    pools = row.pools
    kind = None if pools is None else pools.kind
    binds = kind == "exchange"
    exchanges = binds or getattr(pools, "residence_ms", None) is not None
    moves = row.follow_motion or row.blood_history is not None
    flows = config.blood_flow is not None
    yield "scan_sum: separable", config.scan_sum == "separable"
    yield f"play_sum: {config.play_sum}", config.play_sum not in (None, "cells")
    yield "scan (an image is one contrast, not a tissue)", config.scan is not None
    if config.volume is not None:
        yield "volume.imaging: closed_form", config.volume.imaging != "engine"
        yield "blood_flow in a volume", flows
        # The library takes one map of blood flow for all layers.
        yield "volume beside labelled_blood", row.labelled_blood is not None
    # The library takes one set of pools, and a patient who breathes or beats is drawn at every phase.
    still = [n for n in ("pools", "labelled_blood", "follow_motion") if getattr(row, n)]
    yield f"physiology beside {still}", config.physiology is not None and bool(still)
    yield "blood_flow without blood_history", flows and row.blood_history is None
    yield "blood_history without blood_flow", not flows and row.blood_history is not None
    yield "blood_history beside follow_motion", bool(row.blood_history) and row.follow_motion
    yield "ivim beside pools: perfused", config.ivim is not None and kind == "perfused"
    yield (
        f"diffusion_tensor beside pools: {kind}",
        config.diffusion_tensor and row.mean_diffusivity,
    )
    unknown = [n for n, r in config.inserted_lesions.items() if r.kind.startswith(_NO_EXCHANGE)]
    yield (
        "magnetic_tissue beside pools: exchange",
        config.magnetic_tissue is not None and binds,
    )
    yield f"inserted_lesions {unknown} beside pools: exchange", bool(unknown) and binds
    yield "implants on blood or a patient that moves", bool(config.implants) and moves
    yield f"fibres beside pools: {kind}", config.fibres is not None and row.mean_diffusivity
    yield (
        "susceptibility_dephasing on blood or a patient that moves",
        config.susceptibility_dephasing and moves,
    )
    for name, protocol in config.protocols.items():
        key = f"protocols.{name}"
        yield f"{key}.fat_suppression as a pulse", is_pulse(protocol)
        yield f"{key}.pulses.transmit", bool(protocol.pulses and protocol.pulses.transmit)
        yield (
            f"{key}.pulses on blood or a patient that moves",
            protocol.pulses is not None and moves,
        )
        # Its pulses play each slice in thinner parts, which are not the layers the pools are of.
        yield (
            f"{key}.family: {protocol.family}",
            config.volume is not None and is_multislice(protocol),
        )
    labels = any(p.asl is not None for p in config.protocols.values())
    yield "labelled_blood without a protocol with asl", bool(row.labelled_blood) and not labels
    yield from _of_scanners(config, moves, exchanges)


def _check_motion(config: Any) -> None:
    if not config.spin_physics.follow_motion:
        return
    motions = {
        n: s.errors.motion for n, s in config.scanners.items() if s.errors and s.errors.motion
    }
    if not motions:
        raise ValueError(f"{_KEY}.follow_motion: no scanner has errors.motion to follow")
    for name, motion in motions.items():
        draw = config.scanners[name].errors.draw
        largest = max((s.motion[1] for s in draw.scales.values()), default=1.0) if draw else 1.0
        if motion.rotation_deg * largest > _MOST_TURN_DEG:
            raise ValueError(
                f"{_KEY}.follow_motion: scanners.{name}.errors.motion.rotation_deg reaches "
                f"{motion.rotation_deg * largest:g}; a patient followed through a scan turns by at "
                f"most {_MOST_TURN_DEG:g} (one standard deviation)"
            )


def _ask_library(config: Any) -> None:
    """Let the library make the pools and the label of one patient of each class at each field."""
    row = config.spin_physics
    if row.pools is None and row.labelled_blood is None:
        return
    patients = extension_submodule(
        _KEY, "patient_twin", ("Disease", "PatientSpec", "render_patient")
    )
    labelled = [p for p in config.protocols.values() if p.asl is not None]
    for name in config.patients:
        anatomy, pathology, _ = class_row(name)
        if pathology in GIVEN or name in BODY_CLASSES:
            continue
        options = {"knee_adc": True} if config.knee_adc and anatomy == "knee" else {}
        spec = class_spec(patients, name, **options)
        for field_t in drawn_fields(config):
            try:
                maps = patients.render_patient(
                    spec, matrix=config.matrix, fov_mm=fov_of(config, anatomy), field_t=field_t
                )
                pools_for(maps, row.pools)
                if row.labelled_blood is not None:
                    flow = blood_table(config, "cerebral_blood_flow")
                    label_of(maps, row.labelled_blood, labelled[0], (0.0,), cbf=flow)
            except ValueError as exc:
                raise ValueError(f"{_KEY}, {name} at {field_t:g} T: {exc}") from exc


def check_spin_physics(config: Any) -> None:
    """Refuse by name what the engine does not serve beside these spins, then ask the library."""
    if (row := config.spin_physics) is None:
        return
    if found := [what for what, on in _refused(config) if on]:
        raise ValueError(f"{_KEY} is not served with scanner_twin.{', scanner_twin.'.join(found)}")
    _check_motion(config)
    if row.pools is not None and row.pools.kind == "exchange":
        check_pool_values(row.pools, f"{_KEY}.pools")
    _ask_library(config)
