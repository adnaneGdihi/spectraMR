"""One small config and item of every scan of ``data.scanner_twin.item: quantity``. All data is SIMULATED."""

from __future__ import annotations

import copy
from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
N = 32
GRE = {
    "family": "gradient_echo",
    "tr_ms": 40,
    "te_ms": 5,
    "flip_deg": 12,
    "ideal_spoiling": True,
    "dummies": 4,
}
EPI = {"family": "echo_planar", "tr_ms": 3000, "te_ms": 60, "flip_deg": 90, "dwell_us": 8.0}
#: Per scan: its block, a protocol, and what else its config needs.
SCANS: dict[str, tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = {
    "sodium": ({"scan": {"kind": "sodium"}, "target": "sodium_mm"}, GRE | {"flip_deg": 70}, {}),
    "t1rho": ({"scan": {"kind": "t1rho", "lock_ms": [0, 20, 40]}, "target": "t1rho_ms"}, EPI, {}),
    "elastography": (
        {"scan": {"kind": "elastography", "frequency_hz": 50.0}, "target": "storage_pa"},
        GRE | {"te_ms": 25, "tr_ms": 60}, {"matrix": 48, "fov_mm": {"brain": 224.0}},
    ),
    "thermometry": (
        {"scan": {"kind": "thermometry", "image_times_s": [0, 10, 20],
                  "source": {"kind": "focus", "tissues": ["white_matter"], "peak_w_ml": 4.0, "sigma_mm": 12.0,
                             "on_s": [0, 20]}}, "target": "temperature_change"},
        GRE | {"te_ms": 15}, {},
    ),
    "carbon": (
        {"scan": {"kind": "carbon", "frames": 8}, "target": "kpl"},
        {"family": "echo_planar", "tr_ms": 3000, "te_ms": 60, "dwell_us": 20.0}, {},
    ),
    "xenon": (
        {"scan": {"kind": "xenon", "defects": {"count": [1, 1]}}, "target": "ventilation"},
        {"family": "gradient_echo", "tr_ms": 15, "te_ms": 2.27, "flip_deg": 8, "ideal_spoiling": True,
         "pulse_ms": 1.2},
        {"patients": ["heart/healthy"], "field_t": 1.5},
    ),
    "ventilation": (
        {"scan": {"kind": "ventilation", "frames": 6, "defects": {"count": [1, 1], "ventilation": 0.0}},
         "target": "ventilation"},
        GRE | {"te_ms": 2}, {"patients": ["heart/healthy"], "field_t": 1.5},
    ),
    "fluorine": (
        {"scan": {"kind": "fluorine", "depots": {"tissues": ["white_matter"], "radius_mm": 15.0}},
         "target": "fluorine_mm"},
        GRE | {"flip_deg": 30}, {},
    ),
    "press": (
        {"scan": {"kind": "spectra", "readout": {"kind": "press"}, "metabolites": ["NAA", "Cr", "Cho"],
                  "ppm": [1.8, 3.6]}, "target": "concentrations"},
        {"family": "spin_echo", "tr_ms": 1500, "te_ms": 35, "dwell_us": 500.0}, {"matrix": 16},
    ),
    "mega_press": (
        {"scan": {"kind": "spectra", "readout": {"kind": "mega_press"}, "metabolites": ["GABA", "NAA"],
                  "voxel": {"tissues": ["cortical_grey"], "size_mm": [30.0, 30.0]}},
         "target": "concentrations"},
        {"family": "spin_echo", "tr_ms": 2000, "te_ms": 68, "dwell_us": 500.0}, {},
    ),
    "phosphorus": (
        {"scan": {"kind": "spectra", "readout": {"kind": "phosphorus"}, "metabolites": ["PCr"]},
         "target": "concentrations"},
        {"family": "gradient_echo", "tr_ms": 3000, "te_ms": 0.5, "flip_deg": 90, "dwell_us": 150.0},
        {"matrix": 16, "field_t": 7.0},
    ),
    "deuterium": (
        {"scan": {"kind": "spectra", "readout": {"kind": "deuterium"}, "metabolites": ["HDO", "Glx"],
                  "voxel": {"tissues": ["white_matter"]}}, "target": "concentrations"},
        {"family": "gradient_echo", "tr_ms": 300, "te_ms": 0.5, "flip_deg": 60, "dwell_us": 500.0},
        {"field_t": 7.0},
    ),
}  # fmt: skip


def quantity_row(name: str, *, scan: Any = None, block: Any = None, protocol: Any = None,
                 scanner: Any = None, **over: Any) -> dict[str, Any]:  # fmt: skip
    """The ``scanner_twin`` mapping of the scan ``name`` with these changes."""
    own, play, more = copy.deepcopy(SCANS[name])
    own = own | (block or {})
    own["scan"] |= scan or {}
    row = {"item": "quantity", "patients": ["brain/healthy"], "matrix": N, "corrects": ["noise"]}
    row |= more | {"quantity": own, "protocols": {"p": play | (protocol or {})}} | over
    anatomies = {p.split("/")[0] for p in row["patients"]}
    row.setdefault("protocol_of", {a: ["p"] for a in anatomies})
    quiet = {"snr0": dict.fromkeys(anatomies, 1e7), "acceleration": 1.0, "b0_hz_max": 0.0,
             "b1_range": [1, 1]}  # fmt: skip
    return row | {"scanners": {"a": quiet | (scanner or {})}}


def quantity_scanner(
    name: str, *, device: str = "cpu", serves_kspace: bool = False, **over: Any
) -> Any:
    config = ScannerTwinConfigSchema(**quantity_row(name, **over))
    out = TwinScanner.for_item(config, serves_kspace=serves_kspace)
    out.device = torch.device(device)
    return out


def quantity_of(scanner: Any, *, seed: int = 3, item_seed: int = 5) -> dict[str, Any]:
    return scanner.build(
        "p", patient_class=scanner.config.patients[0], preset="a", patient_seed=seed,
        item_seed=item_seed, coil_seed=1,
    )  # fmt: skip
