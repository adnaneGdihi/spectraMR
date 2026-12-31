"""``data.scanner_twin.fibres`` along the played gradient. All data is SIMULATED."""

import pytest
import torch

from spectramr.data.plane.datasets._scanner_twin_patient_checks import require_patients_of
from spectramr.data.plane.datasets._scanner_twin_record import optional_facts
from spectramr.data.plane.datasets._scanner_twin_tissue import adc_quantity, tissue_prepared
from tests.unit.data.plane.datasets._twin_items import DEVICES, twin_config, twin_item, twin_scanner

DWI = {
    axis: {"tr_ms": 4000, "te_ms": 90, "b_value": 1000, "b_axis": axis}
    for axis in ("x", "y", "z", "trace")
}


def _scanner(patient="brain/healthy", item="session", *, device="cpu", protocols=DWI, **fibres):
    return twin_scanner(patient, item, device=device, protocols=protocols, matrix=64, fibres=fibres)


def _seen(scanner, patient="brain/healthy"):
    maps = scanner.render(patient, 5)
    anatomy = patient.split("/")[0]
    return maps, {a: tissue_prepared(scanner, anatomy, a, maps).adc for a in DWI}


@pytest.mark.parametrize("device", DEVICES)
def test_callosal_fibres_run_across_the_midline(device):
    maps, adc = _seen(_scanner(device=device, populations=1))
    n = maps.pd.shape[-1]
    white = maps.labels == maps.label_names.index("white_matter")
    white[:, : n // 2 - 3] = False
    white[:, n // 2 + 3 :] = False
    assert white.any() and float(adc["x"][white].mean()) > 2 * float(adc["z"][white].mean())


def test_kurtosis_lowers_the_apparent_diffusion_of_grey_matter():
    maps, adc = _seen(_scanner())
    _, flat = _seen(_scanner(kurtosis={"cortical_grey": 0.0}))
    grey = maps.labels == maps.label_names.index("cortical_grey")
    assert bool((adc["x"][grey] < maps.adc[grey]).all())
    assert torch.allclose(flat["x"][grey], maps.adc[grey], rtol=1e-4)


def test_the_trace_is_the_geometric_mean_of_three_axes():
    _, adc = _seen(_scanner())
    three = torch.stack([adc[a] for a in "xyz"]).mean(0)
    # The imaging gradients add under 1 s/mm^2 to each axis.
    assert torch.allclose(adc["trace"], three, rtol=0.01, atol=1e-7)


def test_water_in_axons_and_cells_follows_the_pulses():
    _, still = _seen(_scanner())
    row = {"axon_radius_um": 4.0, "cells": {"cortical_grey": [0.3, 6.0]}, "pulses_ms": [20, 40]}
    maps, adc = _seen(_scanner(**row))
    for name in ("white_matter", "cortical_grey"):
        at = maps.labels == maps.label_names.index(name)
        assert not torch.equal(adc["x"][at], still["x"][at])


@pytest.mark.parametrize(
    ("patient", "item"),
    [("brain/stroke/acute", "scan"), ("brain/tumour", "stack"), ("abdomen/healthy", "scan")],
)
def test_the_item_serves_the_fibres(patient, item):
    row = {"p": DWI["x"]}
    names = {"p": DWI["x"], "q": DWI["z"]} if item == "stack" else row
    layout = "anatomical" if patient.startswith("brain") else "synthetic"
    plain = twin_item(twin_scanner(patient, item, protocols=names))
    fibres = twin_item(twin_scanner(patient, item, protocols=names, fibres={"layout": layout}))
    assert not torch.equal(plain["input"], fibres["input"])


def test_synthetic_fibres_are_those_of_the_patient():
    scanner = _scanner(layout="synthetic")
    first, again, other = (
        tissue_prepared(scanner, "brain", "x", scanner.render("brain/healthy", s)).adc
        for s in (5, 5, 6)
    )
    assert torch.equal(first, again) and not torch.equal(first, other)


@pytest.mark.parametrize(
    ("fibres", "message"),
    [
        ({"axon_share": {"bark": 0.5}}, "no tissue"),
        ({"kurtosis": {"cortical_grey": 9.0}}, "must lie in"),
        ({"cells": {"cortical_grey": [0.9, 30.0]}, "pulses_ms": [20, 40]}, "faster than the ADC"),
    ],
)
def test_what_the_library_does_not_take_is_refused_before_any_scan(fibres, message):
    config = twin_config("brain/healthy", protocols={"p": DWI["x"]}, fibres=fibres)
    with pytest.raises(ValueError, match=message):
        require_patients_of(config)


def test_provenance_and_the_target_name_the_model():
    plain, fibres = twin_scanner("brain/healthy", protocols={"p": DWI["x"]}), _scanner()
    assert "fibres" not in optional_facts(plain.config, plain)
    assert "ASSUMED" in optional_facts(fibres.config, fibres)["fibres"]["values"]
    assert adc_quantity(plain.config) is None
    assert adc_quantity(fibres.config) == "mean_diffusivity"
