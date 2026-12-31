"""Small items of every kind, for the options of a patient. All data is SIMULATED."""

from __future__ import annotations

import copy
import json
from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_kinds import ITEM_KINDS
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_draws import drawn_view
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane_spec.scanner_twin_velocity import VelocityEncoding

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
GRE = {"family": "gradient_echo", "tr_ms": 40, "te_ms": 5, "flip_deg": 12, "ideal_spoiling": True}
TWO = {"p": {"tr_ms": 500, "te_ms": 15}, "q": {"tr_ms": 3000, "te_ms": 60}}
#: Per kind, what its config needs besides a patient and the plain scan below.
KINDS: dict[str, dict[str, Any]] = {
    "scan": {},
    "session": {"protocols": TWO},
    "course": {"course": {}, "protocols": TWO},
    "stack": {"neighbor_slices": 1, "protocols": TWO},
    "volume": {"volume": {"partitions": 4, "slice_mm": 5.0}, "protocols": {"p": GRE | {"dummies": 600}}},
    "series": {
        "protocols": {"p": {"family": "echo_planar", "tr_ms": 2000, "te_ms": 30, "flip_deg": 77,
                            "dwell_us": 8.0}},
        "corrects": ["noise"], "play_sum": "tissues",
        "functional": {"volumes": 8, "regions": 2,
                       "paradigm": {"kind": "blocks", "on_s": 4.0, "off_s": 4.0}},
    },
    "saturation": {
        "protocols": {"p": {k: v for k, v in GRE.items() if k != "ideal_spoiling"} | {"dummies": 60}},
        "corrects": ["noise"],
        "saturation": {"scan": {"kind": "magnetisation_transfer", "offset_hz": 2000.0},
                       "train": {"b1_ut": 5.0, "pulse_ms": 10.0}, "solutes": [], "target": "mt_ratio"},
    },
    "phase_contrast": {
        "protocols": {"p": {"family": "phase_contrast", "tr_ms": 20, "te_ms": 6, "flip_deg": 20}},
        "phase_contrast": {}, "matrix": 64,
    },
    "cine": {
        "protocols": {"p": {"family": "balanced_ssfp", "tr_ms": 4.0, "flip_deg": 45, "dwell_us": 4.0,
                            "pulse_ms": 0.6, "dummies": 0}},
        "cine": {"frames": 2}, "physiology": {"heartbeat": True, "levels": 2},
        "matrix": 112, "field_t": 1.5,
    },
}  # fmt: skip


def twin_config(patients: Any, item: str = "scan", **over: Any) -> ScannerTwinConfigSchema:
    names = [patients] if isinstance(patients, str) else list(patients)
    anatomies = sorted({name.split("/")[0] for name in names})
    quiet = {"snr0": dict.fromkeys(anatomies, 1e7), "acceleration": 1.0, "b0_hz_max": 0.0,
             "b1_range": [1, 1]}  # fmt: skip
    row = {"item": item, "patients": names, "matrix": 32, "protocols": {"p": GRE}}
    row |= copy.deepcopy(KINDS[item]) | copy.deepcopy(over)
    row["protocol_of"] = over.get("protocol_of") or {a: list(row["protocols"]) for a in anatomies}
    row["scanners"] = {"a": quiet | row.pop("scanner", {})}
    return ScannerTwinConfigSchema(**row)


def twin_scanner(patients: Any, item: str = "scan", *, device: str = "cpu", **over: Any) -> Any:
    out = TwinScanner.for_item(twin_config(patients, item, **over), serves_kspace=False)
    out.device = torch.device(device)
    if item == "phase_contrast":
        out.encoding = VelocityEncoding(1.0, "two_point", ("z",))
    return out


def twin_item(
    patients: Any, item: str = "scan", *, seed: int = 3, item_seed: int = 5,
    volunteer: str | None = None, **over: Any,
):  # fmt: skip
    """The item of the first of ``patients``."""
    scanner = (
        patients if isinstance(patients, TwinScanner) else twin_scanner(patients, item, **over)
    )
    config = scanner.config
    kind = config.item
    per_protocol = ITEM_KINDS[kind].per_protocol
    return scanner.build(
        next(iter(config.protocols)) if per_protocol else kind,
        patient_class=config.patients[0], preset="a", patient_seed=seed, item_seed=item_seed,
        coil_seed=1, volunteer=volunteer,
    )  # fmt: skip


def condition_of(scanner: Any, patient: str = "brain/healthy", maps: Any = None) -> tuple[Any, Any]:
    """The maps of the patient of seed 3 and the condition of the item of seed 5."""
    maps = scanner.render(patient, 3, None, "a") if maps is None else maps
    anatomy = patient.split("/")[0]
    gen = scanner.plays(anatomy, "p", "a", 5)[0]
    return maps, scanner.condition(gen, maps, "a", anatomy, 1)


def acquired(scanner: Any) -> Any:
    """The acquisition behind the item of a healthy brain, whose samples of the coils are not scaled."""
    maps = middle = None
    if scanner.config.item == "volume":
        maps = scanner.volume("brain/healthy", 3, None, "a")
        middle = maps[len(maps) // 2]
    middle, condition = condition_of(scanner, maps=middle)
    _, [(_, noise, lines)] = scanner.plays("brain", "p", "a", 5)
    return scanner.acquire("brain", "p", middle if maps is None else maps, condition, lines, noise)


def drawn_scanner(scanner: Any, patient: str, seed: int = 0) -> Any:
    """``scanner`` as an item of the patient ``seed`` finds it."""
    return drawn_view(scanner, patient, "a", 5, 1, seed)[0]


def told(item: dict[str, Any], name: str) -> Any:
    """What the metadata of ``item`` hold as text under ``name``."""
    return json.loads(item["metadata"][name])
