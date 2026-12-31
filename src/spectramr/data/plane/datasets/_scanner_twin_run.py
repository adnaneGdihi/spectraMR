"""``data.scanner_twin.functional`` as the objects of ``spectramr_io``: the paradigm, the activation and the
nuisances of one BOLD run, and the true amplitude it was played with. All data is SIMULATED."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import torch

from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.plane.datasets._scanner_twin_ranges import between

__all__ = ["activation_of", "amplitudes_of", "drained_by", "nuisance_of", "paradigm_of", "runs_of"]


def _blocks(library: Any, row: Any, run_s: float, gen: torch.Generator) -> Any:
    on, off = between(row.on_s, gen), between(row.off_s, gen)
    start = off if row.start_s is None else row.start_s
    count = math.ceil((run_s - start) / (on + off))
    return (library.blocks(on_s=on, off_s=off, count=count, start_s=start),)


def _events(library: Any, row: Any, run_s: float, gen: torch.Generator) -> Any:
    """Every condition once, in random order, then any."""
    order = torch.randperm(row.conditions, generator=gen).tolist()
    onsets: list[list[float]] = [[] for _ in order]
    lengths: list[list[float]] = [[] for _ in order]
    now = between(row.gap_s, gen)
    while order or now < run_s:
        q = order.pop() if order else int(torch.randint(row.conditions, (1,), generator=gen))
        length = between(row.duration_s, gen)
        onsets[q].append(now)
        lengths[q].append(length)
        now += length + between(row.gap_s, gen)
    return tuple(library.Events(tuple(a), tuple(b)) for a, b in zip(onsets, lengths, strict=True))


def _rest(library: Any, row: Any, run_s: float, gen: torch.Generator) -> Any:
    return library.Rest(**row.model_dump(exclude={"kind"}))


def _schedule(library: Any, row: Any, run_s: float, gen: torch.Generator) -> Any:
    return tuple(library.Events(c.onsets_s, c.durations(), c.weights) for c in row.conditions)


#: ``functional.paradigm.kind`` to ``(library module, row, run_s, gen) -> its paradigm``.
_PARADIGMS = {"blocks": _blocks, "events": _events, "rest": _rest, "schedule": _schedule}


def paradigm_of(row: Any, run_s: float, gen: torch.Generator) -> Any:
    names = ("Events", "Rest", "blocks")
    library = part(f"functional.paradigm {row.kind}", "functional_paradigm", names)
    return _PARADIGMS[row.kind](library, row, run_s, gen)


def _head_motion(library: Any, row: Any) -> Any:
    """The library's ``HeadMotion`` of ``nuisance.motion``: a walk, or that of a group."""
    if row.kind == "walk":
        return library.HeadMotion(**row.model_dump(exclude={"kind"}))
    motion = library.HeadMotion.published(row.kind)
    return replace(motion, step_mm=row.step_mm, step_deg=row.step_deg)


def _noise(row: Any) -> Any:
    library = part("functional.nuisance.noise", "functional_noise", ("PhysiologicalNoise",))
    given = {} if row == "published" else row.model_dump()
    if given.get("cycle_length_mm", 0.0) is None:
        del given["cycle_length_mm"]
    return library.PhysiologicalNoise(**given)


def nuisance_of(row: Any, gen: torch.Generator, field_t: float, run_s: float) -> Any:
    library = part("functional.nuisance", "functional_nuisance", ("HeadMotion", "Nuisance"))
    seed = int(torch.randint(0, 2**62, (1,), generator=gen))
    if row is None:
        return library.Nuisance(seed=seed)
    if row == "typical":
        return library.Nuisance.typical(seed)
    if row == "published":
        return library.Nuisance.published(field_t, run_s, seed)
    names = [k for k in type(row).model_fields if k not in ("motion", "noise")]
    sizes = {k: between(getattr(row, k), gen) for k in names}
    if row.noise is not None:
        sizes["noise"] = _noise(row.noise)
    motion = row.motion and _head_motion(library, row.motion)
    return library.Nuisance(**sizes, motion=motion, seed=seed)


def activation_of(row: Any, paradigm: Any, site_seed: int, gen: torch.Generator) -> Any:
    """The library's ``FunctionalSpec``: where the brain activates, by how much and how fast."""
    regions = part("functional", "functional_regions", ("FunctionalSpec",))
    radius = between(row.radius_mm, gen)
    size = row.amplitude_per_s
    size = size if size == "published" else between(size, gen)
    more: dict[str, Any] = {}
    if row.networks is not None:
        more = {"networks": tuple(row.networks), "outside": row.outside}
        radius = None if row.reach_mm is None else between(row.reach_mm, gen)
        if not row.paradigm.takes_regions:
            paradigm = replace(paradigm, regions_per_network=None)
    if row.relative_amplitudes is not None:
        more["relative_amplitudes"] = tuple(row.relative_amplitudes)
    if any(row.amplitude_spread):
        more["amplitude_spread"] = row.amplitude_spread
    if row.hrf is not None:
        library = part("functional.hrf", "functional_paradigm", ("HRF",)).HRF
        if row.hrf == "published":
            more["hrf"] = library.published()
        else:
            shape = row.hrf.model_dump(exclude_none=True)
            if "undershoot_fraction" in shape:
                shape["undershoot_ratio"] = shape.pop("undershoot_fraction")
            more["hrf"] = library(**shape)
    if row.veins is not None:
        library = part("functional.veins", "functional_networks", ("Veins",))
        more["veins"] = library.Veins(**row.veins.model_dump())
    return regions.FunctionalSpec(
        paradigm, site_seed, regions=row.regions, radius_mm=radius, amplitude_per_s=size, **more
    )


def drained_by(row: Any, layers: list[Any]) -> list[Any]:
    """``layers`` with the large vessels that ``functional.veins`` lets drain the regions."""
    if row.veins is None or not row.veins.vessels:
        return layers
    library = part("functional.veins.vessels", "vessel_volume", ("add_cerebral_paths",))
    return list(library.add_cerebral_paths(layers))


def runs_of(
    row: Any, maps: list[Any], scanner: Any, plan: Any, spec: Any, *, noise_seed: int, **options: Any
) -> tuple[Any, ...]:
    """The library's run of ``plan``, or one per echo of ``functional.echo_times_ms``."""
    if row.balloon is not None:
        balloon = part("functional.balloon", "functional_balloon", ("Balloon",)).Balloon
        options["balloon"] = balloon(**row.balloon.model_dump())
    if row.echo_times_ms is None:
        library = part("item: series", "functional_series", ("functional_series",))
        run = library.functional_series(maps, scanner, plan, spec, noise_seed=noise_seed, **options)
        return (run,)
    library = part("functional.echo_times_ms", "functional_echoes", ("multi_echo_series",))
    return library.multi_echo_series(
        maps, scanner, plan, spec, row.echo_times_ms, noise_seed=noise_seed, **options
    ).echoes  # fmt: skip


def amplitudes_of(run: Any, spec: Any) -> torch.Tensor:
    """``(condition, slice, y, x)``: the fall of R2* of each condition, from the size the library
    played in every region."""
    sizes = run.region_fraction.new_tensor(run.record["amplitude"]["per_region"])
    share = run.region_fraction * sizes[:, None, None, None]
    follows = torch.tensor(spec.conditions(len(share)), device=share.device)
    out = share.new_zeros((run.design.shape[-1], *share.shape[1:]))
    return out.index_add_(0, follows, share)
