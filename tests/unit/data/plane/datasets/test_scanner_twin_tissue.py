"""The tissue options in the scans, against values written out here; needs the twins."""

import math
from typing import Any

import pytest
import torch

pytest.importorskip("spectramr_io.tissue_micro", reason="needs a spectramr_io with the twins")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_tissue import tissue_prepared

SP = {"tr_ms": 4000, "te_ms": 90}
PROTOCOLS = {
    "dwi_b0": SP,
    **{f"dwi_{a}": {**SP, "b_value": 1000, "b_axis": a} for a in ("x", "y", "z")},
    "c": {"tr_ms": 4000, "te_ms": 20, "asl": "control"},
    "l": {"tr_ms": 4000, "te_ms": 20, "asl": "label"},
}


def _scanner(protocols=PROTOCOLS, **extra):
    base: dict[str, Any] = {"matrix": 32, "patients": ["brain/tumour"], "protocols": protocols}
    config = ScannerTwinConfigSchema(**base, protocol_of={"brain": list(protocols)}, **extra)
    return TwinScanner(config)


def test_without_an_option_the_maps_are_the_same_object():
    s = _scanner({"a": {**SP, "b_value": 1000}})
    maps = s.render("brain/tumour", 7)
    assert tissue_prepared(s, "brain", "a", maps) is maps


def test_direction_and_perfusion_give_the_apparent_adc_of_the_played_b():
    s = _scanner(item="session", ivim={}, diffusion_tensor=True)
    plain = _scanner(item="session", diffusion_tensor=True)
    maps = s.render("brain/tumour", 7)
    grey = maps.labels == maps.label_names.index("cortical_grey")
    three = torch.stack([tissue_prepared(plain, "brain", f"dwi_{a}", maps).adc for a in "xyz"])
    # The imaging gradients add under 1 s/mm^2 along z.
    assert torch.allclose(three.mean(0)[grey], maps.adc[grey], rtol=0.01)
    assert not torch.allclose(three[0], three[1])
    seen = tissue_prepared(s, "brain", "dwi_x", maps)
    b = s.weightings[("brain", "dwi_x", maps.slice_mm)][0]
    assert b == pytest.approx(1000, rel=1e-3)
    signal = 0.94 * torch.exp(-b * three[0]) + 0.06 * math.exp(-b * 0.01)
    assert torch.allclose(seen.adc[grey], (-signal.log() / b)[grey], rtol=1e-4)


def test_one_perfusion_fraction_replaces_that_of_every_tissue():
    s = _scanner(item="session", ivim={"fraction": 0.3})
    maps = s.render("brain/tumour", 7)
    white = maps.labels == maps.label_names.index("white_matter")
    seen = tissue_prepared(s, "brain", "dwi_x", maps)
    b = s.weightings[("brain", "dwi_x", maps.slice_mm)][0]
    signal = 0.7 * torch.exp(-b * maps.adc) + 0.3 * math.exp(-b * 0.01)
    assert torch.allclose(seen.adc[white], (-signal.log() / b)[white], rtol=1e-4)


def test_a_session_serves_the_label_difference_and_names_the_adc_target():
    s = _scanner(item="session", diffusion_tensor=True)
    seeds = {
        "patient_class": "brain/tumour",
        "preset": "nominal",
        "patient_seed": 7,
        "item_seed": 8,
    }
    item = s.build("session", coil_seed=9, **seeds)
    ref = item["reference_contrasts"]
    assert torch.equal(item["perfusion"][0], ref[4] - ref[5])
    assert float(item["perfusion"].max()) > 0
    assert item["metadata"]["adc_quantity"] == "mean_diffusivity"
    assert [row.get("asl") for row in item["acquisition_params"]][4:] == ["control", "label"]


def test_contrast_uptake_brightens_the_tumour_rim_on_t1():
    rows = {
        "pre": {"tr_ms": 500, "te_ms": 15},
        "post": {"tr_ms": 500, "te_ms": 15, "contrast_minutes": 2},
    }
    s = _scanner(rows, item="session")
    maps = s.render("brain/tumour", 7)
    post = tissue_prepared(s, "brain", "post", maps)
    rim = maps.labels == maps.label_names.index("tumour_rim")
    assert bool((post.t1_ms[rim] < 0.8 * maps.t1_ms[rim]).all())
    assert torch.equal(post.pd, maps.pd)
