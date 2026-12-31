"""``vessel_physics`` of a patient: the net of vessels, the walls and the turbulence that the options of
a slab ask of ``spectramr_io``. All data is SIMULATED.

Net, strains and reversal are drawn from seeds derived from the patient's, so a patient has the same
vessels on every scanner, and an option that is off moves no other draw."""

from __future__ import annotations

import math
from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_vessel_physics import (
    ScannerTwinVesselPhysicsSchema,
    nets_here,
)
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.plane.datasets._scanner_twin_ranges import between
from spectramr.data.plane.datasets._scanner_twin_vessel_nets import disease_record, sex_of
from spectramr.data.plane.datasets._twin_generators import derived_seed

__all__ = [
    "cells_of",
    "lumen_of",
    "lumen_planes",
    "physics_of",
    "physics_record",
    "physics_truth",
    "require_views",
    "reversal_of",
    "share_noise",
    "slab_options",
]


def physics_of(row: Any) -> ScannerTwinVesselPhysicsSchema:
    return getattr(row, "vessel_physics", None) or ScannerTwinVesselPhysicsSchema()


def reversal_of(own: Any, name: str, patient_seed: int) -> dict[str, Any]:
    """The fields of the library's ``Vessel`` for blood that turns round or has a wave of its own, from the
    block ``own``."""
    if own is not None and own.wave is not None:
        return {"shape": "wave", "wave": own.wave}
    if own is None or own.reversal_cm_s is None:
        return {}
    gen = generator_from_seed(derived_seed(patient_seed, f"phase_contrast.reversal.{name}"))
    return {"shape": "triphasic", "reversal_cm_s": between(own.reversal_cm_s, gen)}


def _strains(row: Any, patient_seed: int) -> Any:
    """The library's ``Walls`` of this patient."""
    walls, library = physics_of(row).walls, part("vessel_physics.walls", "vessel_wall", ("Walls",))
    seed = derived_seed(patient_seed, "vessel_wall")
    return library.Walls({} if walls is True else dict(walls), seed=seed)


def slab_options(row: Any, patient_seed: int, jet: Any) -> dict[str, Any]:
    """What ``vessel_volume.vessel_flow`` takes for the options that are on. Turbulence begins behind the
    stenosis ``jet``: a patient without one has none."""
    out, physics = {}, physics_of(row)
    if physics.walls:
        out["walls"] = _strains(row, patient_seed)
    if physics.turbulence and jet is not None:
        library = part("vessel_physics.turbulence", "turbulence", ("Turbulence",))
        out["turbulence"] = library.Turbulence()
    if physics.swirl is not None:
        library = part("vessel_physics.swirl", "vessel_swirl", ("Swirl",))
        out["swirl"] = library.Swirl(physics.swirl.vessel, physics.swirl.share)
    return out


def physics_record(
    row: Any, anatomy: str, names: tuple[str, ...], patient_seed: int, jet: Any
) -> dict:
    """What this patient has of each option that is on, for ``names`` of the vessels."""
    physics, out = physics_of(row), {}
    if physics.branching:
        nets = nets_here(row, anatomy)
        out["net"] = nets[0] if len(nets) == 1 else list(nets)
        if sex := sex_of(physics, anatomy, patient_seed):
            out["sex"] = sex
    if physics.walls:
        strains = _strains(row, patient_seed).strains()
        out["wall_strain"] = {n: strains[n] for n in names if n in strains}
    if physics.turbulence:
        out["turbulence"] = jet is not None
    return out | disease_record(physics, anatomy, patient_seed, jet)


def require_views(row: Any, protocol: Any, lines: int, scans: int, flow: Any) -> None:
    """Ask, before any step, whether the beats leave time for ``views`` lines of ``scans`` encodings."""
    if row.views is not None:
        library = part("phase_contrast.views", "cine_order", ("retrospective_plan",))
        step = scans * protocol.tr_ms * 1e-3
        library.retrospective_plan(lines, row.heart_phases, step, row.views, flow.heartbeat)


def cells_of(flow: Any, vessel: str) -> torch.Tensor:
    """The cells of ``vessel``. Where its branches have waveforms of their own, ``flow.vessel`` numbers these
    and ``flow.group`` names the vessel of each."""
    owner = flow.vessel
    if flow.group is not None:
        owner = torch.as_tensor(flow.group, device=owner.device)[owner]
    return flow.cells[owner == list(flow.record["vessels"]).index(vessel)]


def lumen_of(flow: Any, vessel: str) -> torch.Tensor:
    """``[layer, y, x]``: 1 in the cells of ``vessel``, else 0."""
    lumen = torch.zeros(math.prod(flow.shape), device=flow.cells.device)
    lumen[cells_of(flow, vessel)] = 1.0
    return lumen.reshape(flow.shape)


def lumen_planes(scan: Any, flow: Any, vessel: str, at: tuple[int, ...]) -> list[torch.Tensor]:
    """``[T, y, x]`` share of the voxels of each partition ``at`` that the moving lumen of ``vessel`` fills in
    every heart phase, whose blood it holds."""
    full = scan.blood_fraction  # [T, kz, y, x]
    size = [n // m for n, m in zip(flow.shape, full.shape[1:], strict=True)]
    near = torch.nn.functional.max_pool3d(lumen_of(flow, vessel)[None], size)[0] > 0
    return [full[:, z] * near[z] for z in at]


def physics_truth(row: Any, scan: Any, flow: Any, vessel: str) -> dict[str, torch.Tensor]:
    """The truth that a slab has for the options of ``row``: ``volume_flow_ml_s`` ``[T, kz]`` of ``vessel``
    along +z, which differs between partitions where vessels branch or walls take blood up, and
    ``velocity_spread`` ``[T, x, y, z]`` m/s of turbulent blood along one axis, 0 without a stenosis."""
    out: dict[str, torch.Tensor] = {}
    if any(getattr(row, n, None) for n in ("vessel_physics", "csf", "flow_field")):
        index = list(flow.record["vessels"]).index(vessel)
        out["volume_flow_ml_s"] = scan.volume_flow_ml_s[:, index].to(torch.float32)
    if physics_of(row).turbulence:
        spread = scan.spread_cm_s
        spread = torch.zeros_like(scan.velocity_cm_s[:, 0]) if spread is None else spread
        out["velocity_spread"] = spread.transpose(-1, -3).to(torch.float32) / 100.0
    return out


def share_noise(noise: torch.Tensor, readouts: torch.Tensor) -> torch.Tensor:
    """``noise`` ``[C, E, T, kz, ky, kx]`` with the same values where two phases of a line come from one
    readout: ``readouts`` ``[T, kz, ky]`` numbers them, with every encoding of a line in one number."""
    same = readouts[:, None] == readouts[None]
    first = same.int().argmax(1)  # [T, kz, ky]: the first phase with this readout
    index = first[None, None, ..., None].expand_as(noise)
    return noise.gather(2, index)
