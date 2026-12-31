"""Sodium, T1rho and the fluorine of cells: what the images hold of the values. All data is SIMULATED."""

import math

import pytest

pytest.importorskip("spectramr_io.fluorine", reason="needs a spectramr_io with these scans")

from spectramr.data.plane.datasets._scanner_twin_targets import pooled
from tests.unit.data.plane.datasets._quantity_items import quantity_of, quantity_scanner


def _label(scanner, name):
    maps = scanner.render(scanner.config.patients[0], 3)
    return pooled(maps, (maps.labels == maps.label_names.index(name)).float())[0] > 0.99


def test_a_stated_sodium_concentration_is_the_target_and_brightens_its_tissue():
    plain = quantity_scanner("sodium")
    more = quantity_scanner("sodium", scan={"concentrations": {"white_matter": 90.0}})
    a, b = quantity_of(plain), quantity_of(more)
    white = _label(plain, "white_matter")
    assert b["target"][0][white].unique().tolist() == [90.0]
    assert a["target"][0][white].amax() < 60
    seen = [float((i["input"] * i["scale"])[0][white].mean()) for i in (a, b)]
    assert seen[1] > 1.3 * seen[0]


def test_the_images_of_a_lock_decay_with_the_t1rho_of_the_target():
    scanner = quantity_scanner("t1rho")
    item = quantity_of(scanner)
    white = _label(scanner, "white_matter")
    first, _, last = (float(i[white].mean()) for i in item["input"])
    t1rho = float(item["target"][0][white].mean())
    assert last / first == pytest.approx(math.exp(-40.0 / t1rho), rel=0.05)
    slow = quantity_of(quantity_scanner("t1rho", scan={"t1rho_ms": {"white_matter": 200.0}}))
    assert slow["target"][0][white].unique().tolist() == [200.0]


def test_a_drawn_t1rho_differs_between_patients():
    scanner = quantity_scanner("t1rho", scan={"t1rho_ms": {"white_matter": [60.0, 120.0]}})
    facts = [quantity_of(scanner, seed=s)["metadata"]["quantity"] for s in (3, 3, 4)]
    assert facts[0] == facts[1] != facts[2]


def test_the_fluorine_lies_in_the_depots_and_the_tube():
    item = quantity_of(quantity_scanner("fluorine"))
    held = item["target"][0] > 0
    assert held.any() and not held.all()
    image = item["input"][0]
    assert float(image[held].mean()) > 5 * float(image[~held].mean())
    none = quantity_of(
        quantity_scanner(
            "fluorine", scan={"depots": {"tissues": ["white_matter"], "count": [0, 0]}}
        )
    )
    assert 0 < (none["target"] > 0).sum() < held.sum()
