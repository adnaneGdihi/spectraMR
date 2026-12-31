"""A body from head to pelvis as the patient of an item. All data is SIMULATED."""

import pytest
import torch
from spectramr_io.connected_body import STATIONS, Body, render_body

from spectramr.data.plane.datasets._scanner_twin_body import healthy_twin
from spectramr.data.plane.datasets._scanner_twin_connected_body import (
    body_facts,
    body_spec,
    require_body,
)
from tests.unit.data.plane.datasets._twin_items import DEVICES, twin_config, twin_item, twin_scanner

HEALTHY, DISEASED = "connected_body/healthy", "connected_body/diseased"
CHEST = {"centre_mm": [0.0, 0.0, 190.0]}
ILL = {"parts": ["heart/infarct/chronic", "brain/tumour"], "plane": "axial", **CHEST}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("item", ["scan", "session", "stack", "volume"])
def test_every_kind_that_lists_it_serves_the_body(item, device):
    made = twin_item(HEALTHY, item, connected_body=CHEST, device=device)
    other = twin_item(HEALTHY, item, connected_body={"plane": "sagittal"}, device=device)
    assert made["input"].device.type == device and made["input"].any()
    assert not torch.equal(made["target"], other["target"])


def test_the_maps_are_those_of_the_library():
    maps = twin_scanner(HEALTHY, connected_body=CHEST).render(HEALTHY, 7)
    [own] = render_body(Body(7), matrix=32, fov_mm=480.0, field_t=3.0, centre_mm=(0.0, 0.0, 190.0))
    assert torch.equal(maps.t1_ms, own.t1_ms) and torch.equal(maps.labels, own.labels)
    assert set(maps.record["stations"]) >= {"thorax", "abdomen", "neck"}


def test_a_disease_of_a_part_is_a_lesion_and_the_healthy_twin_differs_there_alone():
    scanner = twin_scanner(DISEASED, connected_body=ILL, matrix=64)
    maps = scanner.render(DISEASED, 3)
    healthy = healthy_twin(maps, scanner.patient_library(), scanner.config)
    changed = maps.t1_ms != healthy.t1_ms
    assert maps.lesion.any() and not healthy.lesion.any()
    assert changed.any() and not (changed & (maps.lesion <= 0)).any()
    assert scanner.visibility(DISEASED, maps)["p"] != 0
    assert twin_item(scanner)["lesion_mask"].any()


def test_a_breath_moves_the_scanned_body_and_not_its_target():
    body = {"physiology": {"breathing": True, "heartbeat": False, "levels": 2}}
    still, moving = (twin_item(HEALTHY, connected_body={}, **o) for o in ({}, body))
    raw = [i["target"] * i["scale"] for i in (still, moving)]
    assert torch.allclose(*raw, rtol=1e-3, atol=1e-3 * float(raw[0].max()))
    assert not torch.allclose(still["input"], moving["input"], rtol=1e-2)


def test_the_options_of_a_patient_reach_the_parts_that_have_them():
    config = twin_config(HEALTHY, connected_body={}, patient_options={
        "age_years": [60, 65], "sex": "male", "details": ["gyri"]}, tissue_cv=0.1)  # fmt: skip
    parts = {p.anatomy: p for p in body_spec(config, 3, healthy=False).parts}
    assert [p for p in parts if parts[p].demographics] == ["prostate", "brain"]
    assert len({parts[p].demographics.age for p in ("prostate", "brain")}) == 1
    assert "gyri" in parts["brain"].details and parts["neck"].tissue_cv == 0.1


@pytest.mark.parametrize("healthy", [False, True])
@pytest.mark.parametrize("name", ["heart/infarct/chronic", "thorax/pneumonia"])
def test_the_chest_is_the_part_that_was_named_also_in_the_healthy_twin(name, healthy):
    config = twin_config(DISEASED, connected_body={"parts": [name], **CHEST})
    body = body_spec(config, 3, healthy=healthy)
    anatomy, pathology = name.split("/")[:2]
    [chest] = [p for p in body.parts if p.anatomy in ("heart", "thorax")]
    assert (chest.anatomy, chest.pathology) == (anatomy, "healthy" if healthy else pathology)


@pytest.mark.parametrize(
    ("parts", "sex"),
    [(["brain/tumour"], "male"), (["brain/tumour", "female_pelvis/fibroid"], "female")],
)
def test_a_body_has_one_sex_that_of_its_pelvis(parts, sex):
    ages = {"age_years": [30, 60]}
    config = twin_config(DISEASED, connected_body={"parts": parts}, patient_options=ages)
    for seed in range(6):
        people = [p.demographics for p in body_spec(config, seed, healthy=False).parts]
        assert {p.sex for p in people if p is not None} == {sex}


def test_a_woman_is_drawn_with_her_pelvis():
    block = {"parts": ["female_pelvis/healthy"], "plane": "axial", "centre_mm": [0, 0, -200]}
    config = twin_config(HEALTHY, connected_body=block)
    require_body(config)
    assert "female_pelvis" in body_facts(config)["connected_body"]["stations_mm"]


@pytest.mark.parametrize(
    ("block", "match"),
    [
        ({"parts": ["abdomen/fatty_liver"]}, "two pools"),
        ({"parts": ["heart/tumour"]}, "tumour"),
        ({"parts": ["brain/tumour"], "centre_mm": [0, 0, 2000]}, "misses the body"),
    ],
)
def test_what_the_library_does_not_draw_stops_the_run(block, match):
    with pytest.raises(ValueError, match=match):
        require_body(twin_config(DISEASED, connected_body=block))


def test_provenance_holds_the_plane_and_the_assumed_heights():
    facts = body_facts(twin_config(DISEASED, connected_body=ILL))["connected_body"]
    assert facts["parts"] == ILL["parts"] and facts["plane"] == "axial"
    assert facts["stations_mm"]["heart"] == 190.0 and "thorax" not in facts["stations_mm"]
    healthy = body_facts(twin_config(HEALTHY, connected_body={}))["connected_body"]
    assert healthy["stations_mm"] == {s.anatomy: s.at_mm for s in STATIONS}
    assert body_facts(twin_config("brain/healthy")) == {}
