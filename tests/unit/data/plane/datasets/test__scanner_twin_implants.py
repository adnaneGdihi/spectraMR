"""A metal implant in the maps, the fields and the scans of an item. All data is SIMULATED."""

import pytest
import torch
from spectramr_io.metal_implant import METAL_LABEL

from spectramr.data.plane.datasets import _scanner_twin_implants as implants
from spectramr.data.plane.datasets._scanner_twin_body import healthy_twin
from spectramr.data.plane.datasets._scanner_twin_implants import (
    implant_facts,
    with_implant_field,
    with_implants,
)
from spectramr.data.plane.datasets._scanner_twin_neighbours import render_slab
from tests.unit.data.plane.datasets._twin_items import DEVICES, twin_config, twin_item, twin_scanner

BRAIN = "brain/healthy"
SCREW = {"kind": "screw", "at_mm": [0, 0, 0]}
SPIN = {"p": {"tr_ms": 500, "te_ms": 15}}


def _with(**row):
    return {"implants": {"brain": SCREW | row}}


def _metal(maps):
    return maps.labels == maps.label_names.index(METAL_LABEL)


def _condition(scanner, maps):
    gen = scanner.plays("brain", "p", "a", 5)[0]
    return scanner.condition(gen, maps, "a", "brain", 7)


def test_the_metal_gives_no_signal_and_leaves_the_rest_of_the_patient():
    maps = twin_scanner(BRAIN, matrix=64, **_with()).render(BRAIN, 3)
    plain = twin_scanner(BRAIN, matrix=64).render(BRAIN, 3)
    where = _metal(maps)
    assert where.any() and not maps.pd[where].any()
    assert torch.equal(maps.pd[~where], plain.pd[~where])
    assert maps.b0_hz is None  # the scanner holds it, so that a target can be without


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("item", ["scan", "session", "stack", "volume"])
def test_it_reaches_the_input_of_every_kind_that_lists_it(item, device):
    fitted = twin_item(BRAIN, item, device=device, **_with())["input"]
    plain = twin_item(BRAIN, item, device=device)["input"]
    assert fitted.isfinite().all() and (fitted - plain).abs().max() > 0.05


def test_a_spin_echo_keeps_more_of_the_signal_near_the_metal_than_a_gradient_echo():
    def kept(**protocol):
        over = {"matrix": 64, **protocol}
        fitted, plain = (
            twin_item(BRAIN, **over, **row) for row in (_with(metal="stainless_steel"), {})
        )
        return float(
            (fitted["input"] * fitted["scale"]).sum() / (plain["input"] * plain["scale"]).sum()
        )

    assert kept(protocols=SPIN) > kept()


def test_stronger_metal_makes_more_field():
    def largest(metal):
        scanner = twin_scanner(BRAIN, **_with(metal=metal))
        return _condition(scanner, scanner.render(BRAIN, 3)).scanner.b0_hz.abs().max()

    assert largest("stainless_steel") > 5 * largest("titanium")


def test_shielding_lowers_the_transmit_field_at_the_metal():
    near = {"share": 0.4, "reach_mm": 20}
    scanner = twin_scanner(BRAIN, matrix=64, **_with(rf_shielding=near))
    maps = scanner.render(BRAIN, 3)
    b1 = _condition(scanner, maps).scanner.b1_scale
    assert b1[_metal(maps)].max() == pytest.approx(0.6) and b1[0, 0] > 0.95
    without = twin_scanner(BRAIN, **_with())
    assert isinstance(_condition(without, without.render(BRAIN, 3)).scanner.b1_scale, float)


def test_an_ideal_target_has_the_metal_but_not_its_field():
    over = {"matrix": 64, "protocols": SPIN, **_with()}
    held = twin_item(BRAIN, **over)
    fixed = twin_item(
        BRAIN, **over, corrects=["noise", "b0", "t2star"], scanner={"target_scanner": "ideal"}
    )
    plain = twin_item(BRAIN, matrix=64, protocols=SPIN)

    def away(item):
        return (item["target"] * item["scale"] - plain["target"] * plain["scale"]).abs().sum()

    assert 0 < away(fixed) < 0.5 * away(held)


@pytest.mark.parametrize("moves", [{}, {"susceptibility": True, "patient_field": "tissue"}])
def test_a_neighbouring_slice_has_its_own_field(moves):
    row = _with(rf_shielding={"share": 0.4, "reach_mm": 20})
    scanner = twin_scanner(BRAIN, "stack", **row, **moves)
    [low, middle, _] = render_slab(scanner, BRAIN, 3, slices=3, slice_mm=5.0, field_t=3.0)
    start = _condition(scanner, middle)
    there = scanner.gas.beside(scanner.config, start, middle, low)
    bare = twin_scanner(BRAIN, "stack", **moves)
    without = bare.gas.beside(bare.config, _condition(bare, middle), middle, low)
    assert not torch.equal(there.scanner.b0_spread_hz, start.scanner.b0_spread_hz)
    total = lambda c: c.scanner.b0_hz + (0 if c.carried is None else c.carried)  # noqa: E731
    own = implants._field(low.record["implant_row"], low)
    assert torch.allclose(total(there), total(without) + own.b0_hz, atol=0.1)
    assert torch.allclose(there.scanner.b1_scale, own.b1_scale)


def test_patients_of_a_class_share_one_field(monkeypatch):
    scanner = twin_scanner(BRAIN, matrix=48, **_with())
    monkeypatch.setattr(implants, "_FIELDS", type(implants._FIELDS)())
    first, second = (_condition(scanner, scanner.render(BRAIN, seed)) for seed in (3, 4))
    assert len(implants._FIELDS) == 1
    assert first.implant.b0_hz is second.implant.b0_hz


def test_the_healthy_twin_keeps_the_implant():
    name = "abdomen/liver_lesion"
    config = twin_config(name, implants={"abdomen": SCREW | {"kind": "hip"}})
    scanner = twin_scanner(name, implants={"abdomen": SCREW | {"kind": "hip"}})
    maps = scanner.render(name, 3)
    twin = healthy_twin(maps, scanner.patient_library(), config)
    assert torch.equal(_metal(twin), _metal(maps)) and _metal(twin).any()


def test_a_class_without_an_entry_has_none():
    config = twin_config([BRAIN, "brain/tumour"], implants={"brain/tumour": SCREW})
    maps = twin_scanner(BRAIN).render(BRAIN, 3)
    assert with_implants(config, BRAIN, maps) is maps
    condition = object()
    assert with_implant_field(config, condition, maps) is condition


def test_provenance_names_the_device_and_its_metal():
    assert implant_facts(twin_config(BRAIN)) == {}
    facts = implant_facts(twin_config(BRAIN, **_with()))["implants"]
    assert facts["devices"]["brain"]["kind"] == "screw"
    assert facts["susceptibility_ppm"]["titanium"] == 182.0


def test_the_field_of_the_metal_follows_the_axis_of_the_magnet():
    from spectramr_io.implant_shapes import implant
    from spectramr_io.metal_implant import with_implant

    fields = {}
    for axis in ("z", "x"):
        scanner = twin_scanner(BRAIN, matrix=48, scanner={"b0_axis": axis}, **_with())
        maps = scanner.render(BRAIN, 3)
        fields[axis] = _condition(scanner, maps).implant.b0_hz
    bare = twin_scanner(BRAIN, matrix=48).render(BRAIN, 3)
    want = with_implant(bare, implant("screw", (0, 0, 0), side=1), b0=(1.0, 0.0, 0.0)).maps.b0_hz
    assert torch.allclose(fields["x"], want, atol=0.1)
    assert (fields["x"] - fields["z"]).norm() > 0.5 * fields["z"].norm()
