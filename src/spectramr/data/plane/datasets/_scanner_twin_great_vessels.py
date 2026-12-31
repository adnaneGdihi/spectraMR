"""The great vessels of one patient: ``vessel_physics.great_vessels`` through ``spectramr_io.aorta_anatomy``,
``aorta_disease`` and ``pulmonary_embolism``. All data is SIMULATED."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, NamedTuple

import torch

from spectramr.config.schemas.data.scanner_twin_chest_nets import AORTA, LUNGS
from spectramr.config.schemas.data.scanner_twin_vessel_nets import NETS_OF
from spectramr.core.quantity_scan import embolised_net
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.plane.datasets._scanner_twin_ranges import between
from spectramr.data.plane.datasets._twin_generators import derived_seed

__all__ = [
    "RR_MS",
    "GreatVessels",
    "chest_speeds",
    "drawn_vessels",
    "painted_abdomen",
    "painted_chest",
    "streams_of",
]

#: Length of the beat of a gated slab.
RR_MS = 1000.0
_KNOB = "vessel_physics.great_vessels"


class GreatVessels(NamedTuple):
    age_years: float
    #: None where the heart does not set the speeds of the net.
    output_l_min: float | None
    disease: str | None
    severity: float

    def record(self) -> dict[str, Any]:
        """What this patient has; the output and the age are of a thorax."""
        out = self._asdict() if self.output_l_min is not None else {}
        out.pop("severity", None)
        return out | {"disease": self.disease and {"name": self.disease, "severity": self.severity}}


def drawn_vessels(physics: Any, anatomy: str, patient_seed: int) -> GreatVessels | None:
    """What this patient draws; None where neither the block nor a thorax is there."""
    if not physics.branching or anatomy not in NETS_OF:
        return None
    row, by_output = physics.chest, NETS_OF[anatomy].by_output
    if physics.great_vessels is None and not by_output:
        return None
    gen = generator_from_seed(derived_seed(patient_seed, "great_vessels"))
    severity = row.disease.severity if row.disease else (0.0, 0.0)
    age, output, there, far = (
        between(v, gen) for v in (row.age_years, row.output_l_min, (0.0, 1.0), severity)
    )
    ill = row.disease is not None and (row.disease.share >= 1 or there < row.disease.share)
    return GreatVessels(
        age, output if by_output else None, row.disease.name if ill else None, far if ill else 0.0
    )


def _with_streams(layers: Any, name: str, streams: tuple[Any, ...]) -> list[Any]:
    """``layers`` whose record holds the flows that are added to that of the net ``name``."""
    held = {"vessel_streams": tuple((name, one) for one in streams)}
    return [replace(m, record={**m.record, **held}) for m in layers] if streams else list(layers)


def _with_aorta(
    layers: Any, name: str, net: Any, drawn: GreatVessels | None, paint: Any, turn: tuple[Any, ...] = ()
) -> list[Any]:  # fmt: skip
    """``layers`` with ``net`` as its aorta ``name``: by ``paint``, or with the disease of ``drawn``. ``turn``: flows
    that are added whether it is ill or not."""
    if drawn is None or drawn.disease is None:
        return _with_streams(paint(layers, net), name, turn)
    library = part(f"{_KNOB}.disease", "aorta_disease", ("diseased_aorta", "paint_aorta"))
    sick = library.diseased_aorta(net, drawn.disease, drawn.severity)
    return _with_streams(library.paint_aorta(layers, sick), name, (*sick.streams, *turn))


def painted_abdomen(
    layers: Any, physics: Any, seed: int, jets: Any, sex: dict[str, str], drawn: GreatVessels | None
) -> list[Any]:
    """``layers`` of an abdomen with the net of its aorta."""
    library = part("vessel_physics.branching", "vessel_anatomy", ("aortic_net", "paint_in_abdomen"))
    size = float(layers[0].record.get("body_size", 1.0))
    net = library.aortic_net(size, seed, jets=jets.get("aorta", ()), **sex)
    return _with_aorta(layers, "aorta", net, drawn, library.paint_in_abdomen)


def _with_lungs(layers: Any, record: dict[str, Any], seed: int, jets: Any) -> Any:
    """``layers`` with the arteries of the lungs of the patient ``record``, whose drawn clot goes for one in them."""
    library = part(_KNOB, "aorta_anatomy", ("pulmonary_net", "paint_in_chest"))
    if (sick := embolised_net(record, seed, jets)) is None:
        net = library.pulmonary_net(record, seed, jets=jets)
        return library.paint_in_chest(layers, {LUNGS: net})
    code = layers[0].label_names.index("pulmonary_embolus")
    bare = part(_KNOB, "net_volume", ("erase",)).erase(
        layers, torch.stack([m.labels == code for m in layers])
    )
    return part(_KNOB, "pulmonary_embolism", ("paint_embolism",)).paint_embolism(bare, sick)


def painted_chest(
    layers: Any, physics: Any, seed: int, jets: Any, sex: dict[str, str], drawn: GreatVessels
) -> list[Any]:
    """``layers`` of a thorax with the nets that ``physics`` asks for, narrowed by ``jets`` or ill."""
    row, record = physics.chest, layers[0].record
    if AORTA in row.nets:
        library = part(_KNOB, "aorta_anatomy", ("thoracic_net", "paint_in_chest", "landmarks_mm"))
        net = library.thoracic_net(
            record, seed, age=drawn.age_years, jets=jets.get(AORTA, ()),
            rr_ms=RR_MS if row.pulse_wave else None, **sex,
        )  # fmt: skip
        turn: tuple[Any, ...] = ()
        if row.helix is not None:
            helix = part(f"{_KNOB}.helix", "aortic_streams", ("ArchHelix",)).ArchHelix
            mark = library.landmarks_mm(net.parts["aorta"])
            turn = (helix("aorta", mark["ascending"], mark["descending"], row.helix),)
        layers = _with_aorta(
            layers, AORTA, net, drawn, lambda m, one: library.paint_in_chest(m, {AORTA: one}), turn
        )
    if LUNGS in row.nets:
        layers = _with_lungs(layers, record, seed, jets.get(LUNGS, ()))
    return list(layers)


def chest_speeds(layers: Any, output_l_min: float | None, profile: str) -> dict[str, Any]:
    """The library's ``Vessel`` of the net in the ``layers`` of a thorax, whose heart puts out ``output_l_min``."""
    if output_l_min is None:
        return {}
    beat = part(_KNOB, "aorta_anatomy", ("aortic_speeds",)).aortic_speeds
    nets = layers[0].record["vessel_nets"]
    return {
        name: beat(net, output_l_min=output_l_min, profile=profile) for name, net in nets.items()
    }


def streams_of(layers: Any) -> tuple[tuple[str, Any], ...]:
    """The net and the request of every flow that a disease or the arch adds."""
    return layers[0].record.get("vessel_streams", ())
