"""Scans of ``data.scanner_twin.quantity`` of what is breathed or injected: hyperpolarised carbon-13 and
xenon-129, and the protons of breathing lungs. SIMULATED; rates and gas values are those of ``spectramr_io``."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import torch

from spectramr.core.quantity_scan import (
    Shot,
    Taken,
    drawn,
    embolised_net,
    library,
    pixels,
    quantity,
    site,
)
from spectramr.core.ranges import between
from spectramr.core.seeding import generator_from_seed

__all__ = ["carbon", "ventilation", "xenon"]

#: Factor on the dissolved image over the gas in the input of a map, so that both are near 1.
DISSOLVED_GAIN = 30.0


def _carbon_options(protocol: Any, scan: Any) -> dict[str, Any]:
    return {"te_ms": protocol.te_ms, "flip_deg": scan.flips_deg[0]}


@quantity("carbon", nucleus="CARBON", options=_carbon_options)
def carbon(shot: Shot) -> Taken:
    names = ("Bolus", "CarbonProtocol", "Rates", "acquire_carbon", "fit_kpl")
    lib, scan, p = library("hyperpolarised_carbon", *names), shot.scan, shot.protocol
    gen = generator_from_seed(shot.seed)
    given = ("peak_mm_s", "arrival_s", "peak_s", "polarisation")
    bolus = lib.Bolus(shape=scan.shape, **drawn({k: getattr(scan, k) for k in given}, gen))
    rates = {
        name: lib.Rates(**drawn(dict(row), gen), status="given") for name, row in scan.rates.items()
    }
    plan = lib.CarbonProtocol(
        scan.frames, 1e-3 * p.tr_ms, scan.start_s, shot.matrix, p.te_ms, p.dwell_us, scan.flips_deg,
        scan.t1_s, scan.t2_ms,
    )  # fmt: skip
    out = lib.acquire_carbon(
        shot.maps, shot.scanner, plan, noise_seed=shot.noise_seed, bolus=bolus, rates=rates
    )

    def analysis(kspace: Any) -> dict[str, Any]:
        return {
            "kpl": lib.fit_kpl(replace(out, kspace=kspace.unflatten(0, (3, scan.frames))))[None]
        }

    times = [scan.start_s + i * plan.interval_s for i in range(scan.frames)] * 3
    facts = {"bolus": out.record["bolus"], "rates": out.record["rates"]}
    truth = {"kpl": pixels(shot.maps, out.kpl)[None]}
    return Taken(out.kspace.flatten(0, 1), truth, tuple(times), facts, analysis=analysis)


def _defects(shot: Shot, gen: torch.Generator) -> list[Any]:
    """The drawn balls of poor lung."""
    if (row := shot.scan.defects) is None:
        return []
    region = library("lung_regions", "LungRegion").LungRegion
    names = ("radius_mm", "ventilation", "membrane", "blood")
    out = []
    for _ in range(int(torch.randint(row.count[0], row.count[1] + 1, (1,), generator=gen))):
        x, y, _ = site(shot.maps, gen, ("lung",))
        out.append(region((x, y), **drawn({name: getattr(row, name) for name in names}, gen)))
    return out


def _behind_clot(shot: Shot) -> list[Any]:
    """The lungs of a pulmonary embolism: less blood behind the clot, more in the other one."""
    if (sick := embolised_net(shot.maps.record, shot.spec.seed)) is None:
        return []
    return list(library("pulmonary_embolism", "perfusion_behind").perfusion_behind(sick))


def _xenon_options(protocol: Any, scan: Any) -> dict[str, Any]:
    pulse = protocol.pulse_ms or library("lung_xenon", "XenonProtocol").XenonProtocol().pulse_ms
    own = {"te_ms": protocol.te_ms, "tr_ms": protocol.tr_ms, "flip_deg": protocol.flip_deg}
    return own | {"pulse_ms": pulse, "dummies": 0}


@quantity("xenon", nucleus="XENON", options=_xenon_options)
def xenon(shot: Shot) -> Taken:
    names = ("XenonGas", "XenonProtocol", "acquire_xenon", "dixon_te_ms", "gas_exchange")
    lib, scan, p = library("lung_xenon", *names), shot.scan, shot.protocol
    gen = generator_from_seed(shot.seed)
    given = ("dose_ml", "polarisation", "lung_ml", "dissolved", "blood_over_barrier", "refill_ms")
    sizes = drawn({k: getattr(scan, k) for k in given}, gen)
    gas = lib.XenonGas(blood_ratio=sizes.pop("blood_over_barrier"), **sizes)
    plan = lib.XenonProtocol(
        shot.matrix, p.tr_ms, p.flip_deg, scan.dissolved_flip_deg, p.te_ms, p.dwell_us,
        t2_star_ms=scan.t2_star_ms, **({} if p.pulse_ms is None else {"pulse_ms": p.pulse_ms}),
    )  # fmt: skip
    regions = [*_defects(shot, gen), *_behind_clot(shot)]
    out = lib.acquire_xenon(
        shot.maps, shot.scanner, noise_seed=shot.noise_seed, gas=gas, protocol=plan, regions=regions
    )
    breathed = pixels(shot.maps, out.xenon_mm) / gas.concentration_mm()
    safe = torch.where(breathed > 0, breathed, 1.0)
    uptake = {
        f"{n}_to_gas": pixels(shot.maps, getattr(out, n)) / safe for n in ("barrier", "blood")
    }

    def analysis(kspace: Any) -> dict[str, Any]:
        try:
            found = lib.gas_exchange(replace(out, gas=kspace[0], dissolved=kspace[1]))
        except ValueError as exc:
            best = lib.dixon_te_ms(shot.maps.field_t)
            raise ValueError(f"{exc}, which is {best:g} ms at {shot.maps.field_t:g} T") from exc
        return {name: found[name][None] for name in ("ventilation", *uptake)}

    def look(images: Any, scale: Any) -> Any:
        gas_image, dissolved = images
        size = gas_image.abs()
        turned = dissolved * gas_image.conj() / size.clamp_min(1e-3 * scale)
        parts = [size, DISSOLVED_GAIN * turned.real, DISSOLVED_GAIN * turned.imag]
        return torch.stack(parts) / scale

    truth = {"ventilation": breathed[None]} | {k: v[None] for k, v in uptake.items()}
    facts = {"gas": out.record["gas"], "regions": out.record["regions"]}
    return Taken(torch.stack([out.gas, out.dissolved]), truth, (0.0, 1.0), facts, look, analysis)


@quantity("ventilation")
def ventilation(shot: Shot) -> Taken:
    lib, scan = library("lung_ventilation", "ventilation_series"), shot.scan
    breath = library("lung_breath", "LungBreath").LungBreath
    gen = generator_from_seed(shot.seed)
    period = between(scan.period_s, gen)
    air = breath(**drawn({"rest_ml": scan.rest_ml, "tidal_ml": scan.tidal_ml}, gen))
    regions = _defects(shot, gen)

    def run(sequence: Any, maps: Any, scanner: Any, *, noise_seed: int | None) -> Any:
        played = shot.play(sequence, maps, scanner, noise_seed=noise_seed)
        return SimpleNamespace(kspace=shot.filled(played.signal, played.k))

    out = lib.ventilation_series(
        replace(shot.spec, lungs=air), shot.sequence, shot.scanner, matrix=shot.matrix,
        fov_mm=shot.maps.fov_mm, frames=scan.frames, interval_s=scan.interval_s, period_s=period,
        noise_seed=shot.noise_seed, regions=regions, device=shot.maps.pd.device, run=run,
    )  # fmt: skip
    # The gas that is fresh at full breath, in the lungs as the first image shows them.
    truth = torch.where(out.lung[0] > 0.5, out.ventilation[0], 0.0)
    facts = {"period_s": period, "lungs": out.record["lungs"], "regions": out.record["regions"]}
    return Taken(out.kspace, {"ventilation": truth[None]}, out.times_s, facts)
