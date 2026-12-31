"""Stiffness and heat: the phase of the images and the library's analysis of it. All data is SIMULATED."""

import pytest

pytest.importorskip("spectramr_io.elastic_wave", reason="needs a spectramr_io with these scans")

from tests.unit.data.plane.datasets._quantity_items import SCANS, quantity_of, quantity_scanner


def test_the_analysis_finds_the_stiffness_and_a_stiffer_tissue_is_the_target():
    item = quantity_of(quantity_scanner("elastography"))
    inside = (item["map_mask"] > 0) & (item["target"] > 0) & (item["target"] < 10000)
    ratio = (item["input_estimate"] / item["target"])[inside]
    assert 0.5 < float(ratio.median()) < 1.5
    stiff = {"stiffness": {"white_matter": {"storage_pa": 6000.0, "loss_pa": 3000.0}}}
    assert (quantity_of(quantity_scanner("elastography", scan=stiff))["target"] == 6000.0).any()
    loss = quantity_of(quantity_scanner("elastography", block={"target": "loss_pa"}))
    assert (loss["target"] == item["loss_pa"]).all()


def test_the_phase_of_the_wave_grows_with_its_motion():
    small, large = (
        quantity_of(quantity_scanner("elastography", scan={"amplitude_um": a})) for a in (2.0, 4.0)
    )
    inside = small["map_mask"][0] > 0
    turned = [i["input"][:, inside].abs().median() for i in (small, large)]
    assert float(turned[1] / turned[0]) == pytest.approx(2.0, rel=0.1)


def test_the_phase_shows_the_heat_and_a_drift_misleads_it():
    item = quantity_of(quantity_scanner("thermometry"))
    hot = item["target"] > 3.0
    found = item["input_estimate"][hot] / item["target"][hot]
    assert float(found.median()) == pytest.approx(1.0, abs=0.15)
    drift = quantity_scanner("thermometry", scan={"drift_hz": 5.0}, corrects=["noise", "drift"])
    moved = quantity_of(drift)
    assert (moved["target"] == item["target"]).all()
    inside = item["map_mask"][0] > 0
    off = (moved["input_estimate"] - item["input_estimate"])[1][inside].median().abs()
    assert float(off) > 1.0


def test_a_needle_heats_and_leaves_a_shadow():
    needle = {"kind": "needle", "tissues": ["white_matter"], "watts": 5.0, "on_s": [0, 20]}
    row = {"image_times_s": [0, 10, 20], "source": needle}
    item = quantity_of(quantity_scanner("thermometry", scan=row))
    assert item["target"][1].amax() > 1.0
    plain = quantity_of(quantity_scanner("thermometry"))
    first = [(i["contrast_kspace"][0] * i["scale"]) for i in (item, plain)]
    assert (first[0] - first[1]).norm() > 1e-3 * first[1].norm()
    assert "Needle" in item["metadata"]["quantity"]
    assert SCANS["thermometry"][0]["scan"]["source"]["kind"] == "focus"


def test_a_tissue_that_blood_cools_more_warms_less():
    cooled = {"density": 1040.0, "capacity": 3600.0, "conductivity": 0.48, "perfusion": 0.5}
    plain = quantity_of(quantity_scanner("thermometry"))
    item = quantity_of(quantity_scanner("thermometry", scan={"thermal": {"white_matter": cooled}}))
    assert float(item["target"].amax()) < 0.8 * float(plain["target"].amax())
