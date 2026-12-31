"""What the body does to a scan: breathing and the heartbeat during it, and the field of its gas. The
library renders and plays; this module says which patient, when. All data is SIMULATED."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

from spectramr.config.schemas.data.scanner_twin_connected_body import BODY
from spectramr.config.schemas.data.scanner_twin_grid import pair, squared
from spectramr.config.schemas.data.scanner_twin_protocol_checks import fat_share
from spectramr.data.plane.datasets._growth_grid import growth_grid
from spectramr.data.plane.datasets._scanner_twin_averages import Repeat, averaged_snr
from spectramr.data.plane.datasets._scanner_twin_carried import breath_field, carrying
from spectramr.data.plane.datasets._scanner_twin_conditions import Condition, suppress_fat
from spectramr.data.plane.datasets._scanner_twin_connected_body import body_spec, render_cut
from spectramr.data.plane.datasets._scanner_twin_dephasing import dephased
from spectramr.data.plane.datasets._scanner_twin_disease import healthy_spec, with_patient_options
from spectramr.data.plane.datasets._scanner_twin_heart import (
    gated_at,
    is_irregular,
    moves,
    played_beats,
)
from spectramr.data.plane.datasets._scanner_twin_library import part, twin_library
from spectramr.data.plane.datasets._scanner_twin_published import same_tissue
from spectramr.data.plane.datasets._scanner_twin_slice_blood import (
    dark_blood,
    flow_of,
    has_blood,
    record_of,
    with_blood_flow,
    with_flow,
)
from spectramr.data.plane.datasets._scanner_twin_spin import with_physics
from spectramr.data.plane.datasets._scanner_twin_structure import recorded_structure

__all__ = [
    "at_gate", "drawn_body", "healthy_twin", "moving_play", "moving_volume", "prepared", "spec_of",
]  # fmt: skip


def spec_of(maps: Any, config: Any = None, *, healthy: bool = False) -> tuple[Any, dict]:
    """The patient ``maps`` shows, or the same one without a disease, and its grid. That of a connected
    body is the library's ``Body``."""
    row = record_of(maps)
    grid = {
        "matrix": squared(tuple(n // maps.oversample for n in maps.pd.shape[-2:])),
        "fov_mm": squared((float(maps.fov_mm[0]), float(maps.fov_mm[1]))),
        "field_t": maps.field_t, "device": maps.pd.device, "oversample": maps.oversample,
    }  # fmt: skip
    if row["anatomy"] == BODY:
        return body_spec(config, row["seed"], healthy=healthy), grid
    spec = twin_library()[2].PatientSpec(
        row["anatomy"], row["pathology"], row["seed"], stage=row.get("stage"),
        head_height_cv=row.get("head_height_cv"), **recorded_structure(row),
    )  # fmt: skip
    spec = spec if config is None else with_patient_options(config, spec)
    return (healthy_spec(spec) if healthy else spec), grid


def healthy_twin(maps: Any, patients: Any = None, config: Any = None) -> Any:
    """The same patient without pathology, on the grid of ``maps``; ``patients`` holds a drawn z."""
    spec, grid = spec_of(maps, config, healthy=True)
    if record_of(maps)["anatomy"] == BODY:
        return render_cut(config, spec, slices=1, slice_mm=float(maps.slice_mm), **grid)[0]
    patients = patients or twin_library()[2]
    step = record_of(maps).get("growth_grid_mm")
    if step is None:
        return same_tissue(patients.render_patient(spec, **grid), maps)
    fine_grid = squared(tuple(round(v / step) for v in pair(grid["fov_mm"])))
    fine = {**grid, "matrix": fine_grid, "oversample": 1}
    cells = tuple(n * grid["oversample"] for n in pair(grid["matrix"]))
    healthy = patients.render_patient(spec, **fine)
    healthy = growth_grid().sample_maps(healthy, cells, oversample=grid["oversample"])
    return same_tissue(healthy, maps)














def prepared(
    config: Any,
    protocol_row: Any,
    maps: Any,
    scanner: Any,
    tissue: Callable[[Any], Any] | None = None,
) -> tuple[Any, Any]:
    """``maps`` and ``scanner`` as ``protocol_row`` scans them, for input and target alike; an
    effect that changes both belongs here. ``maps``: one slice's, or a list of a slab's.
    ``scanner``: a library condition, an item's ``Condition`` (its scanner and target) or None.
    ``tissue``: the protocol's ``tissue_prepared``."""
    tissue = tissue or (lambda m: m)
    share = protocol_row.fat_suppression
    if isinstance(scanner, Condition):
        maps = carrying(maps, scanner.carried)
        if scanner.fat is not None:
            name = next(k for k, row in config.protocols.items() if row is protocol_row)
            share = fat_share(name, protocol_row, scanner.fat)
        scanner = scanner._replace(
            scanner=suppress_fat(scanner.scanner, share),
            target=suppress_fat(scanner.target, share),
        )
    else:
        # An item's averages are those of its scans (``averaged``): its repetitions may differ.
        scanner = averaged_snr(suppress_fat(scanner, share), protocol_row.averages)

    def blood(m: Any) -> Any:
        return with_blood_flow(config, tissue(dark_blood(config, protocol_row, m)))

    maps = dephased(config, maps)
    if isinstance(maps, list):
        return [blood(m) for m in maps], scanner
    return blood(maps), scanner


def drawn_body(config: Any, anatomy: str, protocol: Any, seed: int, names: tuple[str, ...]) -> Any:
    """``(library, physiology)`` as ``seed`` draws it, or None for a patient who holds still."""
    breath, beat = moves(config, anatomy)
    if not (breath or beat):
        return None
    library = part("physiology", "patient_motion", ("draw_physiology", *names))
    drawn = library.draw_physiology(
        seed, breath_hold=protocol.breath_hold, gated=protocol.ecg_gated,
        shots_per_beat=protocol.shots_per_beat, levels=config.physiology.levels,
        period_s=config.physiology.breath_s, rr_ms=config.physiology.rr_ms,
        start=config.physiology.beat_start,
    )  # fmt: skip
    drawn = replace(
        drawn,
        breathing=drawn.breathing if breath else None,
        heartbeat=gated_at(config, protocol, drawn.heartbeat) if beat else None,
    )
    return library, drawn


def moving_volume(
    config: Any, anatomy: str, protocol: Any, layers: list[Any], seed: int, *,
    redraw: Callable[[list[Any], tuple[float, float]], list[Any]], repeat: Repeat | None = None,
    tissue: Callable[[Any], Any] | None = None, b0: tuple[float, float, float] | None = None,
) -> Callable[..., Any] | None:  # fmt: skip
    """``scan(image, seq, scanner, **grid)``: the noise-free scan by ``image`` of the slab ``layers``
    of a patient moving as ``seed`` draws; None for one that holds still. ``redraw`` gives the
    phases of a slab whose lesion was grown. ``b0``: as :func:`moving_play` takes it."""
    seed = repeat.seed if repeat else seed
    drawn = drawn_body(config, anatomy, protocol, seed, ("scan_moving_volume",))
    if drawn is None:
        return None
    library, physiology = drawn
    spec, grid = spec_of(layers[0], config=config)
    grid |= {"slices": len(layers), "slice_mm": float(layers[0].slice_mm)}
    volumes = part("physiology", "patient_volume", ("render_volume",))
    with_field = breath_field(config, spec_of(layers[0], healthy=True)[0], grid, b0)

    def render(phase: tuple[float, float]) -> list[Any]:
        if phase == (0.0, 0.0):
            return layers
        if "lesion_volume" in record_of(layers[0]):
            moved = redraw(layers, phase)
        else:
            moved = volumes.render_volume(spec, **grid, phase=phase)
        moved = dephased(config, same_tissue(list(moved), layers[0]), like=layers[0])
        return prepared(config, protocol, with_field(moved, phase), None, tissue)[0]

    def scan(image: Callable[..., Any], seq: Any, scanner: Any, **kw: Any) -> Any:
        now = repeat.later(physiology, seq) if repeat else physiology
        now = played_beats(config, now, protocol, seq, seed)
        return library.scan_moving_volume(
            seq, render, scanner, now, noise_seed=None, image=image, **kw
        )

    return scan


def _at_phase(
    config: Any, maps: Any, phase: tuple[float, float],
    redraw: Callable[[Any, tuple[float, float]], Any],
) -> Any:  # fmt: skip
    """The patient of ``maps`` drawn again at ``phase``."""
    if "lesion_volume" in record_of(maps):
        return same_tissue(redraw(maps, phase), maps)
    spec, grid = spec_of(maps, config=config)
    return same_tissue(twin_library()[2].render_patient(spec, **grid, phase=phase), maps)


def _home(config: Any, drawn: Any) -> tuple[float, float]:
    """The ``(breath, beat)`` that the target shows."""
    if config.physiology.target_phase == "gate" and drawn.heartbeat is not None:
        return drawn.reference()
    return 0.0, 0.0


def at_gate(
    config: Any, anatomy: str, protocol: Any, maps: Any, seed: int,
    redraw: Callable[[Any, tuple[float, float]], Any],
) -> Any:  # fmt: skip
    """``maps`` as the gate of the scan ``seed`` sees the heart, with ``physiology.target_phase: gate``."""
    if (
        config.physiology is None
        or (drew := drawn_body(config, anatomy, protocol, seed, ())) is None
    ):
        return maps
    home = _home(config, drew[1])
    return maps if home == (0.0, 0.0) else _at_phase(config, maps, home, redraw)


def moving_play(
    config: Any, anatomy: str, protocol: Any, maps: Any, seed: int, tissue: Callable[[Any], Any],
    *, redraw: Callable[[Any, tuple[float, float]], Any], repeat: Repeat | None = None,
    b0: tuple[float, float, float] | None = None,
) -> Callable[..., Any] | None:  # fmt: skip
    """``play(code, scanner, m, offset_mm, options, rest)``, the noise-free signal of the patient of
    ``maps`` moving as ``seed`` draws; None for one that holds still. The scans of a session each
    draw their own periods. ``tissue`` gives the rendered patient what ``maps`` already has, and
    ``redraw`` the phases of a patient whose lesion was grown. ``b0``: the direction of a static field that
    is not the anatomy's."""
    seed = repeat.seed if repeat else seed
    if (drew := drawn_body(config, anatomy, protocol, seed, ("play_moving",))) is None:
        return None
    library, drawn = drew
    home = _home(config, drawn)
    # Each readout of a flowing, beating heart takes the velocity of its part of the beat.
    beats = {"heartbeat": drawn.heartbeat}
    pulsing = drawn.heartbeat is not None and config.blood_flow is not None and has_blood(maps)
    with_field = breath_field(config, *spec_of(maps, healthy=True), b0)

    def render(phase: tuple[float, float]) -> Any:
        if phase == home:
            out = maps
        else:
            moved = _at_phase(config, maps, phase, redraw)
            moved = dephased(config, moved, like=maps)
            out = prepared(config, protocol, with_field(moved, phase), None, tissue)[0]
        if not pulsing:
            return out
        return with_flow(out, flow_of(config.blood_flow, heartbeat=beats["heartbeat"]))

    def play(
        code: Any, scanner: Any, m: int, offset_mm: float, options: Mapping[str, Any], rest: Any
    ) -> Any:
        now = repeat.later(drawn, code.sequence) if repeat else drawn
        now = played_beats(config, now, protocol, code.sequence, seed)
        if is_irregular(config):
            beats["heartbeat"] = now.heartbeat
        scanner, given = with_physics(options, code.sequence, maps, scanner)
        return library.play_moving(
            code.sequence, render, scanner, now, noise_seed=None, matrix=pair(m),
            offset_mm=offset_mm, rest=None if pulsing or home != (0.0, 0.0) else rest, **given,
        ).signal  # fmt: skip

    return play
