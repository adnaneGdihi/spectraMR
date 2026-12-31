"""Carbon, xenon and breathing: images against their maps and the library's analysis. SIMULATED."""

import pytest
import torch

pytest.importorskip("spectramr_io.lung_xenon", reason="needs a spectramr_io with these scans")

from tests.unit.data.plane.datasets._quantity_items import quantity_of, quantity_scanner


def test_the_fit_finds_the_rate_and_a_higher_rate_makes_more_lactate():
    item = quantity_of(quantity_scanner("carbon"))
    inside = (item["map_mask"] > 0) & (item["target"] > 0)
    ratio = (item["input_estimate"] / item["target"])[inside]
    assert float(ratio.median()) == pytest.approx(1.0, abs=0.1)
    rates = {t: {"kpl": 0.04} for t in ("white_matter", "cortical_grey")}
    fast = quantity_of(quantity_scanner("carbon", scan={"rates": rates}))
    lactate = [float((i["input"][8:16] * i["scale"]).sum()) for i in (item, fast)]
    assert lactate[1] > 1.3 * lactate[0]


def test_a_defect_of_the_lung_is_dark_in_the_gas():
    dark = {"count": [1, 1], "ventilation": 0.0, "radius_mm": 50.0}
    none, some = (quantity_of(quantity_scanner("xenon", scan={"defects": d})) for d in (None, dark))
    lost = (none["target"] > 0.9) & (some["target"] < 0.1)
    assert lost.sum() > 5
    gas = [(i["input"][0] * i["scale"])[lost[0]].mean() for i in (none, some)]
    assert gas[1] < 0.4 * gas[0]


@pytest.mark.parametrize("name", ["barrier_to_gas", "blood_to_gas"])
def test_the_dissolved_xenon_shows_the_uptake(name):
    scan = {"defects": None}
    item = quantity_of(quantity_scanner("xenon", scan=scan, block={"target": name}))
    lung = item["target"] > 0.9 * item["target"].amax()
    ratio = (item["input_estimate"] / item["target"])[lung]
    assert float(ratio.median()) == pytest.approx(1.0, abs=0.3)
    # What the network sees of it is of the size of the gas itself.
    assert 0.02 < float(item["input"][1:].abs()[:, lung[0]].mean()) < 5.0


def test_an_echo_that_does_not_part_barrier_from_blood_is_refused_with_the_one_that_does():
    with pytest.raises(ValueError, match=r"2\.23 ms at 1\.5 T"):
        quantity_scanner("xenon", protocol={"te_ms": 3.0})


def test_the_lungs_change_with_the_breath_and_a_defect_does_not_breathe():
    item = quantity_of(quantity_scanner("ventilation", scan={"frames": 12, "defects": None}))
    lung = item["target"][0] > 0.05
    assert lung.any()
    swing = item["input"].std(0) / item["input"].mean(0)
    assert float(swing[lung].mean()) > 2 * float(swing[item["map_mask"][0] > 0][:].median())
    dark = {"count": [1, 1], "ventilation": 0.0, "radius_mm": 60.0}
    less = quantity_of(quantity_scanner("ventilation", scan={"frames": 12, "defects": dark}))
    assert less["target"].sum() < item["target"].sum()
    assert torch.isfinite(less["input"]).all()


def test_an_embolism_takes_the_blood_from_the_lung_behind_it():
    pytest.importorskip("spectramr_io.pulmonary_embolism", reason="needs a thorax")
    from spectramr_io.lung_xenon import dixon_te_ms

    # A clot needs pixels that the gradients reach within the echo time of 1 T, not within that of 1.5 T.
    te = dixon_te_ms(1.0)
    over = {"field_t": 1.0, "matrix": 96, "fov_mm": {"thorax": 320.0}, "block": {"target": "blood_to_gas"},
            "scan": {"defects": None, "t2_star_ms": [18.0, 2.0, 2.0]},
            "protocol": {"te_ms": round(te, 2), "dwell_us": 8.0}}  # fmt: skip
    sides = []
    for name in ("healthy", "pulmonary_embolism"):
        item = quantity_of(quantity_scanner("xenon", patients=[f"thorax/{name}"], **over))
        target = item["target"][0]
        half = target.shape[-1] // 2
        sides.append([float(t[t > 0].mean()) for t in (target[:, :half], target[:, half:])])
    (a, b), (c, d) = sides
    assert a == pytest.approx(b, rel=0.05)
    assert max(c, d) > 1.05 * a and min(c, d) < 0.95 * a
