"""``scanner_twin.magnetic_tissue`` is refused where no patient has it or nothing would show it."""

import pytest
from spectramr_io.brain_iron import IRON_MG_KG

from spectramr.config.schemas.data.scanner_twin_magnetic_tissue import (
    MagneticTissueSchema,
    bleed_row,
    magnetic_field,
)
from spectramr.config.schemas.data.scanner_twin_options import stated
from tests.unit.data.plane.datasets._twin_items import twin_config

SMALL = {"microbleeds": {"count": [1, 3]}}
CLOT = {"haematoma": {"age_days": [0, 20]}}


def _config(patients="brain/healthy", item="scan", over=None, **block):
    return twin_config(patients, item, magnetic_tissue=block, **(over or {}))


@pytest.mark.parametrize(
    ("patient", "item", "block", "over", "match"),
    [
        ("knee/healthy", "scan", {}, {}, "read by brains"),
        ("brain/healthy", "scan", {"field": False}, {}, "needs bleeds or iron"),
        ("brain/healthy", "scan", {"bleeds": {"brain": {}}}, {}, "haematoma, microbleeds or both"),
        ("brain/healthy", "scan", {"bleeds": {"brain/tumour": CLOT}}, {}, "no patient class"),
        (
            "brain/healthy", "scan",
            {"bleeds": {"brain": {"microbleeds": {"count": [1, 2], "tissues": ["csf"]}}}}, {}, "csf",
        ),
        ("brain/healthy", "volume", {"bleeds": {"brain": SMALL}}, {}, "not by volume"),
        ("brain/tumour", "course", {}, {}, "not by course"),
        ("brain/healthy", "scan", {"iron": {}, "field": False}, {"r2_prime": "off"}, "are off"),
        ("brain/healthy", "scan", {"iron": {"putamen": [2, 1]}}, {}, "iron.putamen must be"),
        ("brain/healthy", "scan", {"iron": {"amygdala": [1, 1]}}, {}, "amygdala"),
        (
            "brain/healthy", "scan",
            {"bleeds": {"brain": {"microbleeds": {"count": [0, 2]}}}}, {}, "count must be 1 <=",
        ),
        (
            "brain/healthy", "scan",
            {"bleeds": {"brain": {"haematoma": {"age_days": [-1, 2]}}}}, {}, "age_days must be 0 <=",
        ),
    ],
)  # fmt: skip
def test_what_no_patient_shows_is_refused(patient, item, block, over, match):
    with pytest.raises(ValueError, match=match):
        _config(patient, item, over, **block)


def test_the_nuclei_are_those_of_the_library():
    named = MagneticTissueSchema.model_json_schema()["properties"]["iron"]["anyOf"][0]
    assert set(named["propertyNames"]["enum"]) == set(IRON_MG_KG)


def test_the_longest_key_gives_the_bleed():
    config = _config(
        ["brain/healthy", "brain/tumour"], bleeds={"brain": SMALL, "brain/tumour": CLOT}
    )
    assert (
        bleed_row(config, "brain/tumour").haematoma
        and not bleed_row(config, "brain/healthy").haematoma
    )
    assert magnetic_field(config)


def test_a_config_without_it_states_nothing():
    plain = twin_config("brain/healthy")
    assert "magnetic_tissue" not in stated(plain) and not magnetic_field(plain)
