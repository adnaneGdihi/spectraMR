"""Scans of ``data.scanner_twin.quantity`` whose phase shows what was done to the tissue: a shear wave or
heat. SIMULATED; moduli and thermal values are those of ``spectramr_io``."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import torch

from spectramr.core.quantity_scan import Shot, Taken, drawn, library, pixels, quantity, site
from spectramr.core.seeding import generator_from_seed

__all__ = ["elastography", "thermometry", "wave_of"]


def wave_of(scan: Any, maps: Any, seed: int) -> Any:
    """The shear wave through ``maps``, with the moduli drawn for the patient."""
    gen = generator_from_seed(seed)
    size = drawn({"amplitude_um": scan.amplitude_um}, gen)
    stiffness = {
        name: tuple(drawn({"storage": row.storage_pa, "loss": row.loss_pa}, gen).values())
        for name, row in scan.stiffness.items()
    }
    return library("elastic_wave", "shear_wave").shear_wave(
        maps, frequency=scan.frequency_hz, driver=scan.driver, density=scan.density,
        stiffness=stiffness, **size,
    )  # fmt: skip


def _half_difference(images: Any, scale: Any) -> Any:
    """The phase of the wave at each offset, radians: half that between the two signs of the gradient."""
    plus, minus = images.unflatten(0, (-1, 2)).unbind(1)
    return 0.5 * torch.angle(plus * minus.conj())


@quantity("elastography")
def elastography(shot: Shot, wave: Any = None) -> Taken:
    names = ("MotionEncoding", "acquire_elastography", "stiffness_map")
    lib, scan = library("elastic_wave", *names), shot.scan
    wave = wave_of(scan, shot.maps, shot.seed) if wave is None else wave
    encoding = lib.MotionEncoding(scan.encoding_mt_m, scan.encoding_cycles, scan.encoding_hz)
    out = lib.acquire_elastography(
        shot.sequence, shot.maps, shot.scanner, wave, matrix=shot.matrix, noise_seed=shot.noise_seed,
        encoding=encoding, offsets=scan.offsets, min_amplitude=shot.protocol.min_amplitude,
    )  # fmt: skip
    truth = {name: pixels(shot.maps, getattr(wave, name))[None] for name in ("storage", "loss")}
    inside = truth["storage"][0] > 0

    def analysis(kspace: Any) -> dict[str, Any]:
        measured = replace(out, kspace=kspace.unflatten(0, (scan.offsets, 2)))
        found = lib.stiffness_map(measured, mask=inside)
        return {f"{name}_pa": found[name][None] for name in truth}

    turns = [360.0 * i / scan.offsets for i in range(scan.offsets) for _ in range(2)]
    facts = {"amplitude_um": wave.record["amplitude_um"], "stiffness": wave.record["stiffness"]}
    return Taken(
        out.kspace.flatten(0, 1), {f"{k}_pa": v for k, v in truth.items()}, tuple(turns), facts,
        _half_difference, analysis,
    )  # fmt: skip


def _focus(row: Any, at: tuple[float, float, float], gen: torch.Generator) -> Any:
    own = drawn({k: getattr(row, k) for k in ("sigma_mm", "length_mm", "peak_w_ml")}, gen)
    width = own["sigma_mm"]
    lib = library("tissue_heating", "Spot")
    return lib.Spot(at, (width, width, own["length_mm"]), own["peak_w_ml"], row.on_s)


def _needle(row: Any, at: tuple[float, float, float], gen: torch.Generator) -> Any:
    own = drawn({"watts": row.watts, "length_mm": row.length_mm}, gen)
    turn = 2 * math.pi * float(torch.rand((), generator=gen))
    way = (math.cos(turn), math.sin(turn), 0.0)
    entry = tuple(a + own["length_mm"] * w for a, w in zip(at, way, strict=True))
    fixed = {k: getattr(row, k) for k in ("active_mm", "radius_mm", "reach_mm", "metal")}
    return library("ablation", "Needle").Needle(at, entry, own["watts"], row.on_s, **fixed)


_SOURCES = {"focus": _focus, "needle": _needle}


@quantity("thermometry")
def thermometry(shot: Shot) -> Taken:
    lib = library("ablation", "acquire_thermometry", "temperature_change")
    scan, maps, gen = shot.scan, shot.maps, generator_from_seed(shot.seed)
    source = _SOURCES[scan.source.kind](scan.source, site(maps, gen, scan.source.tissues), gen)
    warm = library("tissue_heating", "Thermal", "heat")
    thermal = {
        name: warm.Thermal(**drawn(dict(row), gen), status="given")
        for name, row in scan.thermal.items()
    }
    heating = warm.heat(maps, [source], scan.image_times_s, core_c=scan.core_c, thermal=thermal)
    if scan.source.kind == "needle":
        maps = source.placed(maps)
    span = scan.image_times_s[-1] - scan.image_times_s[0]
    drift = [scan.drift_hz * (t - scan.image_times_s[0]) / span for t in scan.image_times_s]
    out = lib.acquire_thermometry(
        shot.sequence, maps, shot.scanner, heating, matrix=shot.matrix, noise_seed=shot.noise_seed,
        drift_hz=drift, min_amplitude=shot.protocol.min_amplitude,
    )  # fmt: skip

    def analysis(kspace: Any) -> dict[str, Any]:
        return {"temperature_change": lib.temperature_change(replace(out, kspace=kspace))[1:]}

    return Taken(
        out.kspace, {"temperature_change": out.change_c[1:]}, scan.image_times_s, {"source": repr(source), "thermal": {k: repr(v) for k, v in thermal.items()}},
        lambda images, scale: torch.angle(images[1:] * images[:1].conj()), analysis,
    )  # fmt: skip
