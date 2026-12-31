"""One patient on one scanner as an episode plays it: the maps in place and the drawn condition.
All data is SIMULATED."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.data.plane.datasets._scanner_twin_ids import (
    coil_seed_of,
    patient_seed_of,
    volunteer_of,
)
from spectramr.data.plane.datasets._scanner_twin_place import placed
from spectramr.data.plane.datasets._scanner_twin_targets import map_targets, pooled

__all__ = ["make_scene", "truth_of"]


def make_scene(menu: Any, visits: Any, patient: tuple, preset: str) -> tuple:
    """``(maps, condition)``. With ``visits`` the patient lies in the same place at each of them, and
    the scanner's errors are drawn again."""
    split, name, index = person = patient[:3]
    seed = patient_seed_of(menu.plan, split, name, index)
    volunteer = volunteer_of(menu.scanner, menu.plan, split, name, index)
    place = drawn = menu.seed("scene", (*person, preset), 0)
    if visits is None:
        maps = menu.scanner.render(name, seed, volunteer, preset)
    else:
        maps = visits.maps(patient, preset, seed, volunteer)
        if patient[3:] not in ((), (0,)):
            drawn = menu.seed("scene", (*patient, preset), 0)
    maps = placed(menu.config.scanners[preset], maps, place)
    gen = menu.scanner.conditions(preset, drawn, menu.config.matrix)[0]
    coils = coil_seed_of(menu.plan, menu.config, preset)
    return maps, menu.scanner.condition(gen, maps, preset, menu.anatomy, coils)


def truth_of(env: Any, episode: Any, scale: torch.Tensor) -> dict[str, torch.Tensor]:
    """The true maps of each patient of ``episode`` on the image grid, PD in ``scale``."""
    found = []
    for b, preset in enumerate(episode.presets):
        maps = env._scene(episode.patients[b], preset)[0]
        key = (*episode.patients[b], preset)
        if key not in env._shadings:
            env._shadings[key] = env._scan(
                episode.patients[b], preset, env.menu.localiser, 0
            ).shading
        shading = env._shadings[key]
        found.append(
            {**map_targets(maps, scale[b], shading), "lesion_mask": pooled(maps, maps.lesion)}
        )
    return {k: torch.stack([f[k] for f in found]) for k in found[0]}
