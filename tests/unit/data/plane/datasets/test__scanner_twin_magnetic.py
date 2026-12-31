"""Blood, iron and their field in the maps and the scans of an item. All data is SIMULATED."""

from collections import OrderedDict
from dataclasses import replace

import pytest
import torch
from spectramr_io import tissue_susceptibility
from spectramr_io.tissue_susceptibility import susceptibility_b0

from spectramr.data.plane.datasets import _scanner_twin_magnetic
from spectramr.data.plane.datasets._scanner_twin_body import healthy_twin
from spectramr.data.plane.datasets._scanner_twin_dephasing import dephased, dephasing_facts
from spectramr.data.plane.datasets._scanner_twin_disease import class_row
from spectramr.data.plane.datasets._scanner_twin_magnetic import (
    magnetic_facts,
    magnetic_names,
    require_magnetic,
    with_magnetic_field,
    with_magnetic_tissue,
)
from spectramr.data.plane.datasets._scanner_twin_neighbours import render_slab
from tests.unit.data.plane.datasets._twin_items import DEVICES, twin_config, twin_item, twin_scanner

BRAIN = "brain/healthy"
IRON = {"iron": {"putamen": [2.0, 3.0]}}


def _bleeds(**row):
    return {"magnetic_tissue": {"bleeds": {"brain": row}}}


def _share(maps, name):
    return maps.labels == maps.label_names.index(name) if name in maps.label_names else maps.pd < 0


@pytest.mark.parametrize(
    ("age", "label", "darker"),
    [(1.5, "haemorrhage_acute", True), (10.0, "haemorrhage_late_subacute", False)],
)
def test_the_age_of_the_blood_gives_its_tissue(age, label, darker):
    row = {"haematoma": {"age_days": [age, age], "radius_mm": [10, 10]}}
    scanner = twin_scanner(BRAIN, matrix=64, **_bleeds(**row))
    maps, plain = scanner.render(BRAIN, 3), twin_scanner(BRAIN, matrix=64).render(BRAIN, 3)
    where = _share(maps, label)
    assert where.any() and maps.lesion.any()
    change = (maps.t2_ms - plain.t2_ms)[where].mean()
    assert (change < 0) == darker
    assert torch.equal(maps.t1_ms, scanner.render(BRAIN, 3).t1_ms)
    assert twin_item(scanner)["lesion_mask"].any()


def test_mass_effect_moves_the_tissue_around_the_blood():
    def tissue(push):
        row = {"age_days": [2, 2], "radius_mm": [12, 12], "mass_effect": push}
        return twin_scanner(BRAIN, matrix=64, **_bleeds(haematoma=row)).render(BRAIN, 3)

    still, pushed = tissue(False), tissue(True)
    outside = (still.lesion <= 0) & (pushed.lesion <= 0)
    assert (still.labels != pushed.labels)[outside].any()


def test_microbleeds_are_drawn_in_number_and_share():
    row = {"microbleeds": {"count": [4, 4], "radius_mm": [3, 4], "tissues": ["white_matter"]}}
    maps = twin_scanner(BRAIN, matrix=64, **_bleeds(**row)).render(BRAIN, 3)
    [entry] = maps.record["inserted"]
    assert len(entry["sites"]) == 4 and _share(maps, "microbleed").any()
    some = twin_scanner(BRAIN, **_bleeds(**row, share=0.5))
    assert len({bool(some.render(BRAIN, seed).lesion.any()) for seed in range(8)}) == 2


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("item", ["scan", "session", "stack", "volume", "phase_contrast", "series"])
def test_iron_reaches_the_input_of_every_kind_that_lists_it(item, device):
    with_iron = twin_item(BRAIN, item, magnetic_tissue=IRON, device=device)
    plain = twin_item(BRAIN, item, device=device)
    assert with_iron["input"].device.type == device
    assert not torch.equal(with_iron["input"], plain["input"])


def test_the_healthy_twin_keeps_the_iron_and_not_the_blood():
    block = IRON | _bleeds(haematoma={"age_days": [2, 2], "radius_mm": [8, 8]})["magnetic_tissue"]
    scanner = twin_scanner(BRAIN, magnetic_tissue=block)
    maps = scanner.render(BRAIN, 3)
    healthy = healthy_twin(maps, scanner.patient_library(), scanner.config)
    assert healthy.record["iron_load"] == maps.record["iron_load"]
    assert 2 <= maps.record["iron_load"]["putamen"] <= 3 and maps.lesion.any()
    assert _share(healthy, "putamen").any() and not healthy.lesion.any()


@pytest.mark.parametrize("source", ["published", "assumed"])
def test_iron_raises_the_r2_prime_of_its_nucleus(source):
    def rate(low):
        block = {"iron": {"putamen": [low, low]}}
        scanner = twin_scanner(BRAIN, matrix=64, magnetic_tissue=block, r2_prime=source)
        return dephased(scanner.config, scanner.render(BRAIN, 3)).r2_prime["putamen"]

    assert rate(2.0) > 1.5 * rate(1.0) > 0


def test_the_field_is_that_of_the_library_and_follows_corrects_b0():
    block = {"magnetic_tissue": IRON}
    scanner = twin_scanner(BRAIN, matrix=64, **block)
    [own] = [scanner.render(BRAIN, 3)]
    condition = scanner.condition(torch.Generator().manual_seed(0), own, "a", "brain", 1)
    field = susceptibility_b0(own)
    assert torch.allclose(torch.as_tensor(condition.scanner.b0_hz) - field, field * 0, atol=1e-4)
    again = with_magnetic_field(scanner.config, condition, own)
    assert torch.allclose(again.scanner.b0_hz, condition.scanner.b0_hz, atol=1e-4)
    ideal = {"scanner": {"target_scanner": "ideal"}, "corrects": ["noise", "b0"]}
    off = {"magnetic_tissue": IRON | {"field": False}}
    with_field, without = twin_item(BRAIN, **block, **ideal), twin_item(BRAIN, **off)
    raw = [i["target"] * i["scale"] for i in (with_field, without)]
    assert torch.allclose(*raw, rtol=1e-3, atol=1e-3 * float(raw[1].max()))
    assert with_field["error_b0_hz"].abs().max() > 1


def test_the_field_of_a_disease_needs_no_bleed():
    patient = "brain/haemorrhage/acute"
    on, off = (twin_item(patient, matrix=64, **o) for o in ({"magnetic_tissue": {}}, {}))
    assert not torch.equal(on["target"], off["target"])


def test_a_slab_has_one_load_in_all_its_layers():
    scanner = twin_scanner(BRAIN, "volume", magnetic_tissue=IRON)
    layers = render_slab(scanner, BRAIN, 3, slices=4, slice_mm=5.0, field_t=3.0)
    central = scanner.render(BRAIN, 3)
    assert {str(m.record["iron_load"]) for m in [*layers, central]} == {
        str(central.record["iron_load"])
    }


def test_bodies_smaller_than_a_cell_are_refused_before_a_scan():
    config = twin_config(BRAIN, **_bleeds(microbleeds={"count": [1, 1], "radius_mm": [0.5, 1]}))
    with pytest.raises(ValueError, match=r"bleeds\.brain: .*microbleed of"):
        require_magnetic(config)


def test_other_anatomies_and_an_empty_block_change_nothing():
    config = twin_config([BRAIN, "knee/healthy"], magnetic_tissue={})
    assert class_row("knee/healthy")[0] == "knee"
    marker = object()
    assert with_magnetic_tissue(config, "knee/healthy", 3, marker) is marker
    assert with_magnetic_tissue(config, BRAIN, 3, marker) is marker


def test_provenance_names_the_tissues_and_their_rates():
    row = {
        "haematoma": {"age_days": [2, 20]},
        "microbleeds": {"count": [1, 2], "radius_mm": [5, 6]},
    }
    block = _bleeds(**row)["magnetic_tissue"] | IRON
    config = twin_config(BRAIN, magnetic_tissue=block, r2_prime="published")
    names = set(magnetic_names(config, BRAIN))
    assert {
        "haemorrhage_acute",
        "haemorrhage_chronic",
        "haemosiderin",
        "microbleed",
        "putamen",
    } <= names
    assert "haemorrhage_hyperacute" not in names
    [tissues] = dephasing_facts(config)["r2_prime"]["tissues"].values()
    assert tissues["haemorrhage_acute"]["r2_prime_per_s"] > 100
    assert magnetic_facts(config)["magnetic_tissue"]["iron"] == {"putamen": [2.0, 3.0]}
    assert magnetic_facts(twin_config(BRAIN)) == {}


def test_a_neighbouring_slice_has_its_own_field_beside_the_tissue_that_moves():
    moves = {"susceptibility": True, "patient_field": "tissue"}

    def beside(**over):
        scanner = twin_scanner(BRAIN, "stack", matrix=48, **moves, **over)
        low, middle, _ = render_slab(scanner, BRAIN, 3, slices=3, slice_mm=5.0, field_t=3.0)
        gen = scanner.plays("brain", "p", "a", 5)[0]
        start = scanner.condition(gen, middle, "a", "brain", 7)
        there = scanner.gas.beside(scanner.config, start, middle, low)
        return there.scanner.b0_hz + there.carried, low

    (field, low), (plain, _) = beside(magnetic_tissue=IRON), beside()
    assert torch.allclose(field - plain, susceptibility_b0(low), atol=0.01)


def test_the_field_is_solved_once_per_patient_and_never_for_another(monkeypatch):
    scanner = twin_scanner(BRAIN, matrix=32, magnetic_tissue=IRON)
    solve, solved = tissue_susceptibility.susceptibility_b0, []
    monkeypatch.setattr(_scanner_twin_magnetic, "_FIELDS", OrderedDict())
    monkeypatch.setattr(
        tissue_susceptibility, "susceptibility_b0", lambda m, along: solved.append(1) or solve(m)
    )
    one, again, other = (scanner.render(BRAIN, seed) for seed in (3, 3, 4))
    more_iron = replace(
        one, record={**one.record, "susceptibility_ppm": {k: 2 * v for k, v in one.record["susceptibility_ppm"].items()}}
    )  # fmt: skip
    for maps, solves in ((one, 1), (again, 1), (other, 2), (more_iron, 3), ([one], 4), (one, 4)):
        assert torch.equal(_scanner_twin_magnetic._b0(maps), solve(maps))
        assert len(solved) == solves


def test_the_field_of_iron_follows_the_axis_of_the_magnet():
    fields = {}
    for axis in ("z", "x"):
        scanner = twin_scanner(BRAIN, matrix=48, scanner={"b0_axis": axis}, magnetic_tissue=IRON)
        maps = scanner.render(BRAIN, 3)
        gen = scanner.plays("brain", "p", "a", 5)[0]
        fields[axis] = scanner.condition(gen, maps, "a", "brain", 7).magnetic
    assert torch.equal(fields["x"], susceptibility_b0(maps, (1.0, 0.0, 0.0)))
    assert (fields["x"] - fields["z"]).norm() > 0.1 * fields["z"].norm()


def test_a_table_of_r2_prime_keeps_the_iron_of_the_patient():
    def image(load):
        block = {"field": False, "iron": {"putamen": [load, load]}}
        protocols = {
            "p": {
                "family": "gradient_echo",
                "tr_ms": 60,
                "te_ms": 30,
                "flip_deg": 30,
                "ideal_spoiling": True,
            }
        }
        item = twin_item(
            BRAIN, protocols=protocols, magnetic_tissue=block, r2_prime={"white_matter": 3.0}
        )
        return item["target"] * item["scale"]

    low, high = image(0.0), image(4.0)
    assert (low - high).norm() > 0.01 * low.norm()
