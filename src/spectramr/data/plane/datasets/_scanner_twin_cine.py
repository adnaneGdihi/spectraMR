"""The ``cine`` item: the frames of a beating heart as they were measured, and the noise-free frames or
their class maps as the target. ``spectramr_io.cine`` plays it. All data is SIMULATED."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
import torch

from spectramr.config.schemas.data.scanner_twin_grid import pair
from spectramr.core.heart_twin import instants, pixel_classes
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._scanner_twin_body import drawn_body, prepared, spec_of
from spectramr.data.plane.datasets._scanner_twin_carried import breath_field
from spectramr.data.plane.datasets._scanner_twin_conditions import Condition, input_errors
from spectramr.data.plane.datasets._scanner_twin_heart import beating, breath_gated, longer
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_kinds import HEADROOM, register_item_kind
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.plane.datasets._scanner_twin_play import coils_of
from spectramr.data.plane.datasets._scanner_twin_published import same_tissue
from spectramr.data.plane.datasets._scanner_twin_ranges import span
from spectramr.data.plane.datasets._scanner_twin_targets import unit_coils
from spectramr.data.plane.datasets._twin_generators import derived_seed
from spectramr.infrastructure.physics.fft_ops import sense_adjoint

__all__ = ["CineScanner", "cine_facts", "cine_item"]

_KNOB = "item: cine"


class CineScanner(TwinScanner):
    """A protocol is the sequence of one frame. Its lines are the ``(frame, ky)`` positions, the frame
    outer."""

    def plays(
        self, anatomy: str, protocol: str, preset: str, item_seed: int
    ) -> tuple[torch.Generator, list[tuple[str, int, list[int]]]]:
        del anatomy
        gen = generator_from_seed(item_seed)
        noise_seed = int(torch.randint(0, 2**62, (1,), generator=gen))
        row, ny = self.config.cine, pair(self.config.matrix)[0]
        if row.mode != "real_time":
            return gen, [(protocol, noise_seed, list(range(row.frames * ny)))]
        orders = part(_KNOB, "cine_order", ("ORDERS",)).ORDERS
        comb = int(self.config.scanners[preset].acceleration)
        frame, line, _ = orders["real_time"](ny, row.frames, 1.0, comb)
        return gen, [(protocol, noise_seed, (frame * ny + line).tolist())]


def _physiology(config: Any, protocol: Any, seed: int) -> Any:
    """What the body of the patient does during the cine, as ``seed`` draws it."""
    row = config.cine
    body = drawn_body(config, "heart", protocol, seed, ())[1]
    heart = body.heartbeat
    ny = pair(config.matrix)[0]
    if row.mode == "real_time":
        return replace(body, heartbeat=beating(
            config, heart, seed, ny * row.frames * protocol.tr_ms * 1e-3, gated=False
        ))  # fmt: skip
    heart = beating(config, heart, seed, _room_s(config, body), gated=True)
    gate = (protocol.gate_ms or 0.0) if row.mode == "prospective" else None
    return replace(body, heartbeat=replace(heart, gate_ms=gate))


def _room_s(config: Any, body: Any) -> float:
    """Seconds that hold a gated cine: each segment takes the beats a scanner that misses some waits for, and
    twice that leaves room."""
    segments = -(-pair(config.matrix)[0] // config.cine.views)
    wait = body.heartbeat.rr_ms * 1e-3 / (1.0 - config.physiology.missed_triggers)
    return 4.0 * (segments + 3) * wait * longer(config, body)


def cine_facts(
    config: Any, protocol: str, plays: list[tuple[str, int, list[int]]]
) -> dict[str, Any]:
    """What provenance says of the body in the cine of ``plays``; empty for another item."""
    if config.cine is None:
        return {}
    seed = plays[0][1]
    body = _physiology(config, config.protocols[protocol], seed)
    navigator = {}
    if config.physiology.navigator is not None:
        body, navigator = breath_gated(config, body, seed, _room_s(config, body))
    heart, breath = body.heartbeat, body.breathing
    out = {"rr_ms": heart.rr_ms, "breath_s": breath and breath.period_s}
    if heart.beats_ms:
        out["beats_ms"] = [round(v, 1) for v in heart.beats_ms]
    if heart.triggers_s is not None:
        out["triggers_s"] = [round(v, 4) for v in heart.triggers_s]
    return {"cine": out | ({"navigator": navigator} if navigator else {})}


class _Slice(NamedTuple):
    #: ``[F, C, H, W]`` of the served frames.
    measured: torch.Tensor
    truth: torch.Tensor
    #: The true maps of the served frames, one entry per frame.
    maps: list[Any]
    cine: Any
    frames: list[int]


def _acquired(
    scanner: CineScanner, protocol: str, base: Any, condition: Condition, z_mm: float, body: Any,
    noise_seed: int, comb: int,
) -> _Slice:  # fmt: skip
    """The cine of the slice at ``z_mm`` from the middle of the stack. Errors of the input scan alone are played apart."""
    config, row = scanner.config, scanner.config.cine
    spec, grid = spec_of(base, config)
    render = part(_KNOB, "patient_twin", ("render_slices",)).render_slices
    sequence = scanner.full_sequence("heart", protocol, base.slice_mm)[1]
    with_field = breath_field(config, spec_of(base, healthy=True)[0], grid | {"offset_mm": z_mm})

    def states(phases: list[tuple[float, float]]) -> list[Any]:
        rows = [{"z_mm": z_mm, "phase": phase} for phase in phases]
        out = render(
            spec, grid["matrix"], grid["fov_mm"], grid["field_t"], grid["oversample"],
            grid["device"], rows, op="scanner_twin.item: cine",
        )  # fmt: skip
        out = [same_tissue(replace(m, slice_mm=float(base.slice_mm)), base) for m in out]
        return [with_field(m, phase) for m, phase in zip(out, phases, strict=True)]

    def played(by: Any, seed: int | None) -> Any:
        return part(_KNOB, "cine", ("acquire_cine",)).acquire_cine(
            sequence, states, by, body, frames=row.frames, matrix=pair(config.matrix),
            noise_seed=seed, mode=row.mode, acceleration=comb, views=row.views,
            start_up=row.start_up, method=row.method, inflow=row.inflow,
            offset_mm=condition.offset_mm + z_mm, wall_history=row.wall_history,
        )  # fmt: skip

    if z_mm and config.susceptibility:  # the gas beside this slice
        condition = scanner.gas.beside(config, condition, base, states([(0.0, 0.0)])[0])
    seen = input_errors(condition, sequence, noise_seed)
    cine = played(seen, noise_seed)
    clean = cine if seen is condition.scanner else played(condition.scanner, None)
    frames = list(range(row.frames))
    if row.serve == "ed_es":
        found = instants(cine.states[cine.truth, 1])
        if found is None:
            raise ValueError("scanner_twin.cine.serve: ed_es: no frame at one of the two instants")
        frames = list(found)
    states_of = torch.as_tensor(cine.truth[frames], device=clean.still.device)
    maps = [cine.maps[i] for i in cine.truth[frames]]
    return _Slice(cine.kspace[frames], clean.still[states_of], maps, cine, frames)


def _labels(maps: list[Any]) -> torch.Tensor:
    """``[F, H, W]``: the class of every pixel (``core.heart_twin.CLASSES``). The library states the
    cavity, the wall and the lesion, which reaches papillary muscle in the cavity."""
    truth = part("cine.target", "heart_function", ("ventricle_truth",)).ventricle_truth
    once = {id(m): m for m in maps}  # frames share their states
    found = [truth(m) for m in once.values()]
    classes = pixel_classes(
        torch.stack([v["cavity"] for v in found]), torch.stack([v["wall"] for v in found]),
        torch.stack([m.lesion >= 0.5 for m in once.values()]), maps[0].oversample,
    )  # fmt: skip
    at = {key: i for i, key in enumerate(once)}
    return classes[[at[id(m)] for m in maps]].float()


def _function(slices: list[_Slice], serve: str) -> dict[str, torch.Tensor]:
    """The numbers the library states for the heart of the item."""
    middle = slices[len(slices) // 2]
    record = middle.maps[0].record["heart"]
    out = {k: torch.tensor(record[k], dtype=torch.float32)
           for k in ("ejection_fraction", "stroke_share")}  # fmt: skip
    if serve == "ed_es":
        rest, peak = (m.record["heart"]["now"]["area_mm2"] for m in middle.maps)
        out["fractional_area_change"] = torch.tensor(1.0 - peak / rest, dtype=torch.float32)
    return out


@register_item_kind("cine", scanner=CineScanner)
def cine_item(
    scanner: CineScanner, *, protocol: str, patient_class: str, preset: str, patient_seed: int,
    item_seed: int, coil_seed: int, volunteer: str | None = None,
) -> dict[str, Any]:  # fmt: skip
    """``input`` and ``target`` ``[F, H, W]``: the frames of one slice, or the end-diastolic frames of
    every slice and then the end-systolic ones (``cine.serve: ed_es``)."""
    config, row = scanner.config, scanner.config.cine
    base = scanner.render(patient_class, patient_seed, volunteer, preset)
    gen, [(_, noise_seed, _)] = scanner.plays("heart", protocol, preset, item_seed)
    condition = scanner.condition(gen, base, preset, "heart", coil_seed)
    p, comb = config.protocols[protocol], int(config.scanners[preset].acceleration)
    condition = prepared(config, p, base, condition)[1]
    body = _physiology(config, p, noise_seed)
    step, slices, navigators = base.slice_mm + row.slice_gap_mm, [], []
    for i in range(row.slices):
        z_mm, seed, now = (i - (row.slices - 1) / 2) * step, noise_seed, body
        if row.slices > 1:  # every slice is a scan of its own: another noise and another start
            seed = derived_seed(noise_seed, f"slice:{i}")
            starts = torch.rand(2, generator=generator_from_seed(seed)).tolist()
            breath, heart = body.breathing, body.heartbeat
            now = replace(
                body, breathing=breath and replace(breath, start=starts[0]),
                heartbeat=replace(heart, start=span(config.physiology.beat_start, starts[1])),
            )  # fmt: skip
        if config.physiology.navigator is not None:
            now, seen_by = breath_gated(config, now, seed, _room_s(config, now))
            navigators.append(seen_by["efficiency"])
        slices.append(_acquired(scanner, protocol, base, condition, z_mm, now, seed, comb))
    coils = coils_of(condition.scanner, config.matrix)
    if condition.shaded:
        coils = unit_coils(coils)[0]

    def combined(kspace: torch.Tensor) -> torch.Tensor:  # [N, C, H, W] -> [N, H, W]
        maps = coils[None].expand(len(kspace), -1, -1, -1)
        return sense_adjoint(kspace, maps).abs().reshape(-1, *kspace.shape[-2:])

    def ordered(parts: list[torch.Tensor]) -> torch.Tensor:  # slices of [F, ...] -> frame outer
        return torch.stack(parts, 1).flatten(0, 1)

    # A comb of every ``comb``-th line folds the image at a ``comb``-th of its brightness.
    observed = comb * combined(ordered([s.measured for s in slices]))
    scale = HEADROOM * observed.amax()
    if row.target == "labels":
        target = ordered([_labels(s.maps) for s in slices])
    else:
        target = combined(ordered([s.truth for s in slices])) / scale
    one, frames = slices[0].cine, slices[0].frames
    seen = one.states[one.truth[frames]].repeat(row.slices, 0)
    about = {k: one.record[k] for k in ("method", "scan_s", "beats", "states", "through_slice_mm",
                                        "history_error", "order_error", "order_case",
                                        "settling_lines")}  # fmt: skip
    if row.inflow:
        about |= {k: one.record[k] for k in ("inflow", "inflow_gain")}
    if navigators:
        about["navigator_efficiency"] = navigators
    if row.wall_history:
        about["wall_gain"] = one.record["wall_gain"]
    about["offset_mm"] = [s.cine.record["offset_mm"] for s in slices]
    item = {
        "input": observed / scale,
        "target": target,
        "frame_time_s": torch.as_tensor(
            np.repeat(one.frame_time_s[frames], row.slices), dtype=torch.float32
        ),
        "frame_contraction": torch.as_tensor(seen[:, 1], dtype=torch.float32),
        "frame_breath": torch.as_tensor(seen[:, 0], dtype=torch.float32),
        "scale": scale,
        "metadata": {"cine": json.dumps(about)},
    }
    return item | (_function(slices, row.serve) if config.heart_function else {})
