"""``data.scanner_twin.geometry_check``: the places of the vials of a phantom in the input scan of each preset
against the true ones, for the provenance. All data is SIMULATED."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_families import THINNING, thinned
from spectramr.config.schemas.data.scanner_twin_geometry import vial_places
from spectramr.config.schemas.data.scanner_twin_grid import fov_of, pair
from spectramr.data.plane.datasets._scanner_twin_draws import view_of
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.infrastructure.physics.fft_ops import ifft2c

__all__ = ["geometry_facts"]

_KNOB = "geometry_check"
#: One draw of the errors for all runs, so that two provenances compare.
_SEED = 0
#: What belongs to a patient and not to a phantom.
_OF_PATIENTS = {
    "physiology": None, "blood_flow": None, "susceptibility": False,
    "susceptibility_dephasing": False, "patient_field": None, "r2_prime": "off", "ivim": None,
    "diffusion_tensor": False, "fat_spectrum": False,
}  # fmt: skip


def _phantom(config: Any, row: Any, places: list, anatomy: str, slice_mm: float, field_t: float, device: Any) -> Any:  # fmt: skip
    library = part(_KNOB, "vial_phantom", ("Vial", "vial_phantom"))
    vials = [
        library.Vial(f"vial {i}", place, row.radius_mm, row.t1_ms, row.t2_ms)
        for i, place in enumerate(places)
    ]
    return library.vial_phantom(
        vials, matrix=pair(config.matrix), fov_mm=fov_of(config, anatomy), slice_mm=slice_mm,
        field_t=field_t, device=device,
    )  # fmt: skip


def _scanned(scanner: Any, anatomy: str, protocol: str, preset: str, maps: Any) -> torch.Tensor:
    """The root sum of squares of the input scan, with every line."""
    gen, noise, _ = scanner.conditions(preset, _SEED, scanner.acquired(protocol))
    condition = scanner.condition(gen, maps, preset, anatomy, _SEED)
    lines = list(range(pair(scanner.acquired(protocol))[0]))
    scan = scanner._scan(anatomy, protocol, maps, condition, lines, noise)
    return ifft2c(scan.measured).abs().square().sum(0).sqrt()


def geometry_facts(scanner: Any, slice_mm: dict[str, float]) -> dict[str, Any]:
    """``{"geometry_check": {preset/anatomy/protocol: distortion}}``, in mm, rad and degrees; empty without
    the option. ``edge_mm`` is the mean width of the edges, ``found`` counts the vials that were found."""
    if (row := scanner.config.geometry_check) is None:
        return {}
    # Every line is read: what is left out is not a distortion.
    protocols = {
        name: p.model_copy(
            update={"sequence": {k: v for k, v in p.sequence.items() if k not in THINNING}}
        )
        for name, p in scanner.config.protocols.items()
        if thinned(p)
    }
    plain = view_of(scanner, {}, protocols, **_OF_PATIENTS)
    config = plain.config
    compare = part(_KNOB, "compare_geometry", ("find_discs", "distortion"))
    out: dict[str, Any] = {}
    for preset in config.scanners:
        for anatomy, names in config.protocol_of.items():
            if anatomy not in slice_mm:
                continue
            fov = fov_of(config, anatomy)
            places = vial_places(row, fov)
            maps = _phantom(
                config, row, places, anatomy, slice_mm[anatomy], plain.field_t(preset), plain.device
            )
            for name in names:
                image = _scanned(plain, anatomy, name, preset, maps)
                discs = compare.find_discs(image, places, row.radius_mm, fov_mm=fov)
                pairs = [(d, p) for d, p in zip(discs, places, strict=True) if d is not None]
                entry: dict[str, Any] = {"found": len(pairs), "vials": len(places)}
                if len(pairs) > 3:
                    found = compare.distortion(
                        [d.centre_mm for d, _ in pairs], [p for _, p in pairs]
                    )
                    entry |= asdict(found)
                    entry["edge_mm"] = sum(d.edge_mm for d, _ in pairs) / len(pairs)
                out[f"{preset}/{anatomy}/{name}"] = entry
    return {_KNOB: out}
