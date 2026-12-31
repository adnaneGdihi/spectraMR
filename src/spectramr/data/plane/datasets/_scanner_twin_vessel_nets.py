"""The nets of arteries of one patient, their diseases, and the flow that a net without inertia lacks:
``vessel_physics`` through ``spectramr_io.vessel_anatomy`` and ``vessel_disease``. All data is SIMULATED."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_vessel_nets import (
    NETS_OF,
    named_parts,
    net_part,
    net_parts,
)
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._scanner_twin_great_vessels import (
    drawn_vessels,
    painted_abdomen,
    painted_chest,
)
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.plane.datasets._scanner_twin_ranges import between
from spectramr.data.plane.datasets._twin_generators import derived_seed

__all__ = ["disease_record", "exchanges", "parts_in", "require_sac", "sex_of", "with_nets"]


def sex_of(physics: Any, anatomy: str, patient_seed: int) -> str | None:
    """Whose calibres the net of this patient has; None for the library's own or a net without them."""
    if anatomy not in NETS_OF or not NETS_OF[anatomy].sexed:
        return None
    if physics.sex != "drawn":
        return physics.sex
    gen = generator_from_seed(derived_seed(patient_seed, "vessel_anatomy.sex"))
    return ("male", "female")[int(torch.randint(0, 2, (), generator=gen))]


def _stenoses(anatomy: str, jet: Any) -> dict[str, tuple[Any, ...]]:
    """The stenosis ``jet`` by its net, on the part as the library names it."""
    if jet is None or jet.vessel not in net_parts(anatomy):
        return {}
    net, name = net_part(anatomy, jet.vessel)
    return {net: (replace(jet, vessel=name),)}


def _willis(layers: Any, physics: Any, seed: int, jets: Any, sex: dict[str, str], great: Any) -> Any:
    library = part("vessel_physics.branching", "vessel_anatomy", ("add_circle_of_willis",))
    return library.add_circle_of_willis(layers, seed=seed, jets=jets.get("circle_of_willis", ()))


def _carotids(layers: Any, physics: Any, seed: int, jets: Any, sex: dict[str, str], great: Any) -> Any:
    library = part("vessel_physics.branching", "vessel_anatomy", ("add_carotid_bifurcations",))
    height = between(physics.fork_mm, generator_from_seed(derived_seed(seed, "fork")))
    return library.add_carotid_bifurcations(layers, seed=seed, fork_mm=height, jets=jets, **sex)


_PAINT: dict[str, Callable[..., Any]] = {
    "brain": _willis, "abdomen": painted_abdomen, "neck": _carotids, "thorax": painted_chest,
}  # fmt: skip


def _aneurysm(one: Any, patient_seed: int) -> dict[str, Any] | None:
    """What the library's ``with_aneurysm`` takes for this patient, None for one without a sac."""
    if one is None:
        return None
    seed = derived_seed(patient_seed, "vessel_disease")
    gen = generator_from_seed(seed)
    there, *sizes = (between(v or (0, 0), gen) for v in ((0.0, 1.0), one.dome_mm, one.neck_mm))
    if one.share < 1 and there >= one.share:
        return None
    given = zip(("dome_mm", "neck_mm"), sizes, (one.dome_mm, one.neck_mm), strict=True)
    how = {name: size if stated else None for name, size, stated in given}
    return how | {"at_mm": one.at_mm, "direction": one.direction, "seed": seed}


def with_nets(
    physics: Any, anatomy: str, layers: list[Any], jet: Any, patient_seed: int
) -> list[Any]:
    """``layers`` with the nets of this patient, narrowed where ``jet`` is on one of their parts, and with the
    diseases of ``physics``."""
    jets, sex = _stenoses(anatomy, jet), sex_of(physics, anatomy, patient_seed)
    painted = list(
        _PAINT[anatomy](
            layers, physics, derived_seed(patient_seed, "vessel_anatomy"), jets,
            {"sex": sex} if sex else {}, drawn_vessels(physics, anatomy, patient_seed),
        )
    )  # fmt: skip
    if (sac := _aneurysm(physics.aneurysm, patient_seed)) is not None:
        net, name = net_part(anatomy, physics.aneurysm.part)
        library = part("vessel_physics.aneurysm", "vessel_disease", ("with_aneurysm",))
        ill = library.with_aneurysm(painted[0].record["vessel_nets"][net], name, **sac)
        painted = _repainted(painted, net, ill, {})
        if not painted[0].record["vessel_diseases"][net][f"{name}_sac"]["volume_mm3"]:
            raise ValueError(
                f"vessel_physics.aneurysm: the sac on {physics.aneurysm.part} lies outside the slab"
            )
    if physics.plaque is not None and jets:
        library = part("vessel_physics.plaque", "vessel_disease", ("Plaque",))
        gen = generator_from_seed(derived_seed(patient_seed, "vessel_disease.plaque"))
        plaque = library.Plaque(**physics.plaque.model_dump(), angle=between((0.0, 6.28), gen))
        [(net, [own])] = jets.items()
        ill = painted[0].record["vessel_nets"][net]
        painted = _repainted(painted, net, ill, {own.vessel: plaque})
    return painted


def require_sac(physics: Any, anatomy: str, layers: list[Any]) -> None:
    """Refuse a sac that ``layers``, those of a patient who may have none, do not reach."""
    one = physics.aneurysm
    if one is None or one.share >= 1:  # then this patient has shown it
        return
    net, name = net_part(anatomy, one.part)
    healthy = layers[0].record["vessel_nets"][net]
    if f"{name}_sac" in healthy.parts:
        return
    sac = _aneurysm(one.model_copy(update={"share": 1.0}), 0)
    library = part("vessel_physics.aneurysm", "vessel_disease", ("with_aneurysm",))
    path = library.with_aneurysm(healthy, name, **sac).parts[f"{name}_sac"]
    z = [layers[i].record["volume"]["z_mm"] for i in (0, -1)]
    if path.points_mm[:, 2].max() < z[0] or path.points_mm[:, 2].min() > z[1]:
        raise ValueError(f"vessel_physics.aneurysm: the sac on {one.part} lies outside the slab")


def _repainted(layers: list[Any], name: str, net: Any, plaques: dict[str, Any]) -> list[Any]:
    """``layers`` with ``net`` in the place of the net ``name`` that they hold. Its lumen covers the old one, so
    what stands in for that in between is not seen."""
    volume = part("vessel_physics.branching", "net_volume", ("erase", "net_cells"))
    library = part("vessel_physics.plaque", "vessel_disease", ("paint_diseased_net",))
    old = layers[0].record["vessel_nets"][name]
    gone = torch.zeros(
        (len(layers), *layers[0].pd.shape), dtype=torch.bool, device=layers[0].pd.device
    )
    gone.view(-1)[volume.net_cells(old, layers)] = True
    others = {n: v for n, v in layers[0].record["vessel_nets"].items() if n != name}
    bare = [
        replace(m, record={**m.record, "vessel_nets": others}) for m in volume.erase(layers, gone)
    ]
    return list(library.paint_diseased_net(bare, name, net, plaques=plaques))


def parts_in(layers: list[Any]) -> dict[str, Any]:
    """The library's path of every part of the nets in ``layers``, by the name that a configuration gives it."""
    nets = layers[0].record.get("vessel_nets", {})
    return {name: nets[net].parts[own] for name, (net, own) in named_parts(nets).items()}


def exchanges(physics: Any, anatomy: str, patient_seed: int) -> tuple[tuple[str, Any], ...]:
    """The net and the library's request of every flow that is added to it."""
    out, names = [], ("NeckJet", "SacVortex", "Separation")
    if (one := physics.separation) is not None:
        library = part("vessel_physics.separation", "vessel_separation", names)
        (net, own), (_, parent) = (net_part(anatomy, n) for n in (one.part, one.parent))
        out.append((net, library.Separation(own, parent, one.strength, one.length_radii)))
    if (sac := physics.aneurysm) is not None and _aneurysm(sac, patient_seed) is not None:
        library = part("vessel_physics.aneurysm", "vessel_separation", names)
        net, own = net_part(anatomy, sac.part)
        if sac.neck_jet is not None:
            out.append((net, library.NeckJet(own, sac.neck_jet)))
        if sac.vortex is not None:
            out.append((net, library.SacVortex(own, sac.vortex)))
    return tuple(out)


def disease_record(physics: Any, anatomy: str, patient_seed: int, jet: Any) -> dict[str, Any]:
    """What this patient has of the diseases that are on; a size of None is the library's draw, which
    ``metadata.blood`` of the item holds."""
    out: dict[str, Any] = {}
    if (great := drawn_vessels(physics, anatomy, patient_seed)) is not None:
        out["great_vessels"] = great.record()
    if physics.aneurysm is not None:
        sac = _aneurysm(physics.aneurysm, patient_seed)
        out["aneurysm"] = sac and {k: sac[k] for k in ("dome_mm", "neck_mm")}
    if physics.plaque is not None:
        out["plaque"] = jet is not None
    return out
