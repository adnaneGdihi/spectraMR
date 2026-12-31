"""``data.scanner_twin.implants``: whom it is in and what it is not simulated with."""

from typing import get_args

import pytest
from pydantic import ValidationError
from spectramr_io.implant_shapes import IMPLANTS, METALS

from spectramr.config.schemas.data.scanner_twin_implants import (
    ImplantSchema,
    implant_row,
    shielded,
)
from tests.unit.data.plane.datasets._twin_items import twin_config

SCREW = {"kind": "screw", "at_mm": [0, 0, 0]}
BRAIN = "brain/healthy"


def test_the_kinds_and_metals_are_those_of_the_library():
    fields = ImplantSchema.model_fields
    assert set(get_args(fields["kind"].annotation)) == set(IMPLANTS)
    assert set(get_args(get_args(fields["metal"].annotation)[0])) == set(METALS)


def test_the_longest_key_holds():
    config = twin_config(
        [BRAIN, "brain/tumour"],
        implants={"brain": SCREW, "brain/tumour": SCREW | {"side": "right"}},
    )
    assert implant_row(config, "brain/tumour")[0] == "brain/tumour"
    assert implant_row(config, BRAIN)[0] == "brain"
    assert implant_row(config, "knee/healthy") is None
    assert not shielded(config)


@pytest.mark.parametrize(
    ("over", "message"),
    [
        ({"implants": {"knee": SCREW}}, "no patient class"),
        ({"implants": {"brain": SCREW | {"kind": "tooth"}}}, "hip"),
        (
            {"implants": {"brain": SCREW | {"rf_shielding": {"share": 1, "reach_mm": 9}}}},
            "less than 1",
        ),
        ({"susceptibility": True, "susceptibility_dephasing": True}, "susceptibility_dephasing"),
        ({"item": "volume", "scanner": {"concomitant": True}}, "closed_form"),
        ({"item": "course"}, "implants"),
    ],
)
def test_what_it_refuses(over, message):
    over = {"implants": {"brain": SCREW}} | over
    with pytest.raises(ValidationError, match=message):
        twin_config(BRAIN, over.pop("item", "scan"), **over)


def test_its_field_is_an_error_of_b0_and_t2star():
    with pytest.raises(ValidationError, match="'b0', 't2star'"):
        twin_config(
            BRAIN,
            implants={"brain": SCREW},
            corrects=["noise"],
            scanner={"target_scanner": "ideal"},
        )
