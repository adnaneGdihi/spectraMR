"""The blood of a patient: speeds and stenosis drawn from the patient's seed, and in a slab the
library's flow of its vessels. All data is SIMULATED, and every speed is an ASSUMPTION of
``spectramr_io.vessel_flow``."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np

from spectramr.config.schemas.data.scanner_twin_grid import pair
from spectramr.config.schemas.data.scanner_twin_phase_contrast import VESSELS_OF
from spectramr.config.schemas.data.scanner_twin_vessel_nets import net_part
from spectramr.config.schemas.data.scanner_twin_vessel_physics import nets_here
from spectramr.config.schemas.data.scanner_twin_vessels import (
    SLAB_VESSELS_OF,
    slab_blood,
    slab_vessels,
)
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets import _scanner_twin_great_vessels as great
from spectramr.data.plane.datasets import _scanner_twin_vessel_nets as nets
from spectramr.data.plane.datasets import _scanner_twin_vessel_physics as physics
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.plane.datasets._scanner_twin_ranges import between
from spectramr.data.plane.datasets._twin_generators import derived_seed

__all__ = [
    "LEAST_VOXELS",
    "Blood",
    "blood_entry",
    "blood_of",
    "blood_record",
    "flow_library",
    "require_resolved",
    "require_throat",
    "slab_flow",
    "slab_record",
    "slab_vessel",
    "with_vessels",
]

#: Voxels across a vessel below which its velocities are mostly partial volume.
LEAST_VOXELS = 3.0
#: Factors on the half widths of one head that cover those of every head the library draws (within 5 %
#: of the mean along x and y; the height is fixed).
_HEADS = tuple((x, y) for x in (0.9, 1.0, 1.11) for y in (0.9, 1.0, 1.11))


class Blood(NamedTuple):
    #: The library's ``Vessel`` of each named vessel, with the patient's speeds.
    speeds: dict[str, Any]
    #: The library's ``Jet``, or None.
    jet: Any
    #: The vessel whose volume flow is served.
    through: str
    #: What ``vessel_volume.vessel_flow`` takes for walls and turbulence.
    options: dict[str, Any] | None = None
    #: The net and the request of every flow of ``vessel_separation.with_exchange``.
    added: tuple[tuple[str, Any], ...] = ()
    #: The cardiac output that sets the speeds of the net of a thorax; None elsewhere.
    output_l_min: float | None = None


def flow_library(knob: str = "item: phase_contrast") -> Any:
    return part(knob, "vessel_flow", ("Jet", "VESSELS", "add_cerebral_vessels", "vessel_velocity"))


def blood_of(row: Any, anatomy: str, patient_seed: int) -> Blood:
    """The blood ``row`` states for one patient: the same on every scanner, in a slice and a slab."""
    library = flow_library()
    known, gen = library.VESSELS, generator_from_seed(derived_seed(patient_seed, "phase_contrast"))
    scale = between(row.speed_scale, gen)
    speeds = {}
    # A net comes last, so that the vessels beside it keep their speeds.
    vessels = tuple(dict.fromkeys((*VESSELS_OF[anatomy], *nets_here(row, anatomy))))
    chest = great.drawn_vessels(physics.physics_of(row), anatomy, patient_seed)
    output = scale * chest.output_l_min if chest and chest.output_l_min is not None else None
    for name in () if output is not None else vessels:
        own, vessel = row.speeds.get(name), known[name]
        # Drawn for every vessel, so that naming one leaves the speeds of the others.
        systole, diastole = (
            between((v, v) if r is None else r, gen)
            for v, r in (
                (vessel.systolic_cm_s, own and own.systolic_cm_s),
                (vessel.diastolic_cm_s, own and own.diastolic_cm_s),
            )
        )
        back = physics.reversal_of(own, name, patient_seed)
        if "reversal_cm_s" in back:
            back["reversal_cm_s"] *= scale
        speeds[name] = replace(
            vessel, systolic_cm_s=scale * systole, diastolic_cm_s=scale * diastole, **back
        )
    jet, through = None, vessels[0]
    if row.jet is not None:  # drawn after the speeds
        narrowing = between(row.jet.narrowing, gen)
        peak = row.jet.peak_cm_s and between(row.jet.peak_cm_s, gen)
        if row.jet.share >= 1 or between((0.0, 1.0), gen) < row.jet.share:
            names = ("centre_mm", "length_mm")
            where = {n: v for n in names if (v := getattr(row.jet, n)) is not None}
            jet = library.Jet(row.jet.vessel, narrowing, peak, **where)
        named = row.jet.vessel.partition(".")[0]  # of a part, the net where there are several
        if output is not None:
            through = net_part(anatomy, row.jet.vessel)[0]
        elif named in known and known[named].direction[2]:
            through = named
    added = nets.exchanges(physics.physics_of(row), anatomy, patient_seed)
    return Blood(speeds, jet, through, physics.slab_options(row, patient_seed, jet), added, output)


def blood_record(blood: Blood, names: tuple[str, ...]) -> dict[str, Any]:
    """What was drawn of ``names``: peak speeds in cm/s, and the stenosis."""
    jet = blood.jet
    return {
        "vessels_cm_s": {
            n: {"systolic": v.systolic_cm_s, "diastolic": v.diastolic_cm_s}
            | ({"reversal": v.reversal_cm_s} if getattr(v, "reversal_cm_s", 0) else {})
            for n, v in ((n, blood.speeds[n]) for n in names if n in blood.speeds)
        },
        "stenosis": jet
        and {
            "vessel": jet.vessel, "narrowing": jet.narrowing, "centre_mm": jet.centre_mm,
            "length_mm": jet.length_mm,
        },
    }  # fmt: skip


def slab_record(config: Any, anatomy: str, patient_seed: int) -> dict[str, Any]:
    """``{"blood": what flows in the slab of this patient}``; empty where nothing does."""
    if (row := slab_blood(config)) is None:
        return {}
    names = slab_vessels(row, SLAB_VESSELS_OF)[anatomy]
    drawn = blood_of(row, anatomy, patient_seed)
    facts = physics.physics_record(row, anatomy, names, patient_seed, drawn.jet)
    if drawn.output_l_min is not None:  # as speed_scale leaves it
        facts["great_vessels"]["output_l_min"] = drawn.output_l_min
    return {"blood": blood_record(drawn, names) | facts}


def blood_entry(config: Any, anatomy: str, patient_seed: int, layers: list[Any]) -> dict[str, str]:
    """:func:`slab_record` as the item's metadata, with the vessels that miss ``layers``: JSON, so
    that a batch carries one key."""
    record = slab_record(config, anatomy, patient_seed)
    if record:
        left_out = [f"vessel_{kind}_left_out" for kind in ("paths", "nets")]
        if ill := layers[0].record.get("vessel_diseases"):
            record["blood"]["diseases"] = ill
        record["blood"]["left_out"] = [n for k in left_out for n in layers[0].record.get(k, [])]
    return {name: json.dumps(row, sort_keys=True) for name, row in record.items()}


def slab_vessel(blood: Blood, anatomy: str) -> str:
    """The vessel whose volume flow through the partitions is served: the narrowed one if it runs
    through them, else the largest of the anatomy."""
    return blood.through if anatomy != "brain" or _narrowed_through(blood) else "sagittal_sinus"


def _narrowed_through(blood: Blood) -> bool:
    known = part("volume: flowing blood", "vessel_volume", ("THROUGH",)).THROUGH
    return blood.jet is not None and blood.jet.vessel in known


def _slab_library() -> Any:
    names = ("vessel_flow", "add_cerebral_paths")
    return part("volume: flowing blood", "vessel_volume", names)


def with_vessels(row: Any, anatomy: str, layers: list[Any], patient_seed: int) -> list[Any]:
    """``layers`` with the net that ``row`` asks for, or with large vessels painted in a brain, which is
    drawn without any."""
    if nets_here(row, anatomy):
        jet = blood_of(row, anatomy, patient_seed).jet
        return nets.with_nets(physics.physics_of(row), anatomy, layers, jet, patient_seed)
    return list(_slab_library().add_cerebral_paths(layers)) if anatomy == "brain" else layers


def require_throat(
    layers: list[Any], jet: Any, heads: tuple[tuple[float, float], ...] = ((1.0, 1.0),)
) -> None:
    """Refuse a stenosis whose throat is not in the slab of ``layers``, where the vessel would not be
    narrowed: for a cerebral vessel, in the head of the patient scaled by each of ``heads``; for a
    part of a net, in this patient."""
    if jet is None:
        return
    z, half = [m.record["volume"]["z_mm"] for m in layers], float(layers[0].slice_mm) / 2
    low, high, places = z[0] - half, z[-1] + half, [jet.centre_mm]
    ways = [parts[jet.vessel]] if jet.vessel in (parts := nets.parts_in(layers)) else []
    if jet.vessel in layers[0].record.get("vessel_paths", {}):
        paths = part("volume: flowing blood", "vessel_path", ("cerebral_paths",)).cerebral_paths
        rx, ry, rz = layers[0].record["pial_semi_axes_mm"]
        ways = [paths((fx * rx, fy * ry, rz))[jet.vessel] for fx, fy in heads]
    if ways:
        places = []
        for path in ways:
            way, at, _ = path.dense(0.5)
            s = way[-1] / 2 if jet.centre_mm is None else jet.centre_mm
            if not 0 <= s <= way[-1]:
                raise ValueError(
                    f"jet.centre_mm: {s:g} mm is not on the way of {jet.vessel}, {way[-1]:.0f} mm long"
                )
            places.append(float(np.interp(s, way, at[:, 2])))
    if out := [round(p, 1) for p in places if p is not None and not low <= p <= high]:
        raise ValueError(
            f"jet.centre_mm: the stenosis of {jet.vessel} is at a height of {out[0]:g} mm, outside the "
            f"slab from {low:g} to {high:g} mm; move it, or raise partitions or slice_mm"
        )


def slab_flow(
    layers: list[Any], blood: Blood, *, profile: str, inflow: bool, frames: int = 1
) -> Any:
    """The library's ``VolumeFlow`` of ``layers``. ``frames`` above 1 are the phases of a beat, else
    the flow is its mean over the beat."""
    require_throat(layers, blood.jet)
    gated: dict[str, Any] = {}
    if frames > 1:
        beat = part("phase_contrast.heart_phases", "patient_motion", ("Heartbeat",))
        gated = {"frames": frames, "heartbeat": beat.Heartbeat(rr_ms=great.RR_MS)}
    # The lumen of a net is narrowed already.
    jet = None if blood.jet is None or blood.jet.vessel in nets.parts_in(layers) else blood.jet
    speeds = blood.speeds | great.chest_speeds(layers, blood.output_l_min, profile)
    flow = _slab_library().vessel_flow(
        layers, profile=profile, speeds=speeds, jet=jet, inflow=inflow, **gated, **(blood.options or {})
    )
    for net, one in (*blood.added, *great.streams_of(layers)):
        library = part("vessel_physics", "vessel_separation", ("with_exchange",))
        flow = library.with_exchange(flow, layers, layers[0].record["vessel_nets"][net], one)
    return flow


def _voxels_across(layers: list[Any], flow: Any, voxel_mm: tuple[float, float, float]) -> dict:
    """Voxels ``(x, y, z)`` per diameter of each vessel, along its way through ``layers``."""
    painted = layers[0].record.get("vessel_paths", {})
    known = part("volume: flowing blood", "vessel_path", ("cells_across",))
    heights = [m.record["volume"]["z_mm"] for m in layers]
    half = float(layers[0].slice_mm) / 2
    h, w = layers[0].pd.shape
    cell_mm2 = math.prod(f / n for f, n in zip(layers[0].fov_mm, (h, w), strict=True))
    found = {}
    for name in flow.record["vessels"]:
        if name in painted:
            faces = (heights[0] - half, heights[-1] + half)
            found[name] = known.cells_across(painted[name], faces, voxel_mm)
        else:
            middle = physics.cells_of(flow, name) // (h * w) == len(layers) // 2
            area = int(middle.sum()) * cell_mm2
            found[name] = 2 * math.sqrt(area / math.pi / (voxel_mm[0] * voxel_mm[1]))
    return found


def require_resolved(config: Any, layers: list[Any], blood: Blood, slab: Any, where: str) -> None:
    """Refuse a grid with less than ``LEAST_VOXELS`` voxels across a vessel, before any step, and
    a stenosis that would miss the slab in some head."""
    # From the block: this patient may be one without the stenosis.
    row = slab_blood(config)
    try:
        require_throat(layers, getattr(row, "jet", None), _HEADS)
        nets.require_sac(physics.physics_of(row), layers[0].record["anatomy"], layers)
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from exc
    # Without the stenosis: the cells listed beside a jet are fewer.
    # A net is held by the cells of the simulation, whatever the voxels are.
    held = layers[0].record.get("vessel_nets", {})
    flow = slab_flow(layers, blood._replace(jet=None, options=None, added=()), profile="plug", inflow=False)
    rows, cols = (f / n for f, n in zip(layers[0].fov_mm, pair(config.matrix), strict=True))
    voxel = (cols, rows, float(slab.slice_mm))
    across = _voxels_across(layers, flow, voxel)
    if thin := {
        n: round(v, 2) for n, v in across.items() if n not in held and v < LEAST_VOXELS - 1e-6
    }:
        raise ValueError(
            f"{where}: {thin} voxels across the vessel at (x, y, z) {[round(v, 2) for v in voxel]} "
            f"mm, at least {LEAST_VOXELS:g} are needed: raise scanner_twin.matrix, or lower fov_mm "
            "or slice_mm"
        )
