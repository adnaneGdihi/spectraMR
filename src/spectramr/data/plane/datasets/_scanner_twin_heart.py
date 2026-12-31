"""How the simulated heart of an item works and beats: its patient's function, drawn once, and its
scan's rhythm and trigger errors. All data is SIMULATED."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_anatomy import ANATOMIES
from spectramr.config.schemas.data.scanner_twin_heart import heart_row, spans
from spectramr.config.schemas.data.scanner_twin_physiology import filling_of
from spectramr.core.heart_twin import heart_function, library
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._scanner_twin_ranges import span
from spectramr.data.plane.datasets._twin_generators import derived_seed

__all__ = [
    "beating",
    "breath_gated",
    "engine_plays",
    "function_of",
    "gated_at",
    "is_irregular",
    "longer",
    "moves",
    "played_beats",
]


def function_of(config: Any, spec: Any) -> Any:
    """The ``HeartFunction`` of the patient ``spec``; None without a row for its class."""
    if spec.anatomy != "heart" or config.heart_function is None:
        return None
    name = "/".join(p for p in (spec.anatomy, spec.pathology, spec.stage) if p)
    if (row := heart_row(config, name)) is None:
        return None
    gen = generator_from_seed(derived_seed(spec.seed, "heart_function"))
    units = torch.rand(2, generator=gen).tolist()
    sizes = [span(limits, u) for limits, u in zip(spans(row).values(), units, strict=True)]
    return heart_function(row, *sizes)


def is_irregular(config: Any) -> bool:
    """Whether the scans need a rhythm or triggers drawn for their length."""
    row = config.physiology
    return bool(row.rhythm or row.missed_triggers or row.false_triggers or row.navigator)


def gated_at(config: Any, protocol: Any, heartbeat: Any) -> Any:
    """``heartbeat`` with the filling of the config, and the gate of ``protocol`` where it states one."""
    if heartbeat is not None and filling_of(config) == "one_wave":
        full = library("heart_filling", ("Filling",)).Filling(0.25, 0.0)
        heartbeat = replace(heartbeat, filling=full)
    if heartbeat is None or heartbeat.gate_ms is None or protocol.gate_ms is None:
        return heartbeat
    return replace(heartbeat, gate_ms=protocol.gate_ms)


def beating(config: Any, heartbeat: Any, seed: int, duration_s: float, *, gated: bool) -> Any:
    """``heartbeat`` with the rhythm of ``config`` for a scan of ``duration_s``, waits included, and,
    if ``gated``, the R waves its scanner detects."""
    row = config.physiology
    if heartbeat is None or not is_irregular(config):
        return heartbeat
    draws = library("rhythm_draws", ("draw_beats", "draw_triggers"))
    if (rhythm := row.rhythm) is not None:
        heartbeat = draws.draw_beats(
            heartbeat, rhythm.kind, derived_seed(seed, "rhythm"), 1.1 * duration_s + 5.0,
            **rhythm.options,
        )  # fmt: skip
    if gated and (row.missed_triggers or row.false_triggers):
        heartbeat = draws.draw_triggers(
            heartbeat, derived_seed(seed, "triggers"), duration_s,
            missed=row.missed_triggers, false=row.false_triggers,
        )  # fmt: skip
    return heartbeat


def played_beats(config: Any, physiology: Any, protocol: Any, seq: Any, seed: int) -> Any:
    """``physiology`` with the beats of a scan that plays ``seq`` once; as it is for a regular heart
    whose every beat is seen."""
    heart = physiology.heartbeat
    if heart is None or not is_irregular(config):
        return physiology
    seconds, gated = float(seq.duration_s), heart.gate_ms is not None
    if gated:
        shots = library("scanner_errors", ("excitations",)).excitations(seq)
        groups = -(-shots // heart.shots_per_beat)
        # The group itself, and the waits before it: a wave that comes too early or is missed is one
        # more beat. Twice that leaves room for the rhythm.
        busy = heart.gate_ms * 1e-3 + heart.shots_per_beat * seconds / shots
        wait = heart.rr_ms * 1e-3 / (1.0 - config.physiology.missed_triggers)
        seconds = 2.0 * (groups + 5) * (busy + wait) * longer(config, physiology)
    now = replace(physiology, heartbeat=beating(config, heart, seed, seconds, gated=gated))
    return breath_gated(config, now, seed, seconds)[0] if gated else now


def longer(config: Any, physiology: Any) -> float:
    """How many times longer a gated scan of this patient takes when its navigator passes over waves."""
    if config.physiology.navigator is None:
        return 1.0
    beat = library("patient_motion", ("Heartbeat",)).Heartbeat
    regular = beat(rr_ms=physiology.heartbeat.rr_ms, gate_ms=0.0)
    seconds = 100.0 * physiology.breathing.period_s
    seen = breath_gated(config, replace(physiology, heartbeat=regular), 0, seconds)[1]
    return 1.0 / seen["efficiency"]


def breath_gated(config: Any, physiology: Any, seed: int, scan_s: float) -> tuple[Any, dict]:
    """``physiology`` whose scanner reads after those R waves of ``scan_s`` seconds that the navigator takes, and
    the library's record of it; as it is, and an empty one, without a navigator."""
    if (row := config.physiology.navigator) is None:
        return physiology, {}
    navigator = library("cine_navigator", ("Navigator", "navigated"))
    own = navigator.Navigator(row.window, row.error, derived_seed(seed, "navigator"))
    return navigator.navigated(physiology, own, scan_s)


def moves(config: Any, anatomy: str) -> tuple[bool, bool]:
    """Whether the anatomy breathes and beats in the scans of ``config``."""
    row, (breath, beat) = config.physiology, ANATOMIES[anatomy].moves
    if row is None:
        return False, False
    return row.breathing and breath, row.heartbeat and beat


def engine_plays(config: Any, preset: str, anatomy: str) -> bool:
    """Whether the engine plays every scan of ``anatomy`` on ``preset``, whatever its protocol."""
    return bool(
        config.scanners[preset].played or config.spin_physics or any(moves(config, anatomy))
    )
