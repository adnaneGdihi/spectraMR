"""``data.scanner_twin.rodent``: the animals a config may ask for, and what it may not ask of them."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_anatomy import ANATOMIES
from spectramr.config.schemas.data.scanner_twin_rodent import _OF_HUMANS, RODENTS
from tests.unit.config.schemas.data.test_scanner_twin_kinds import SWITCH


def rodents(anatomy: str = "mouse_brain", **over: Any) -> dict[str, Any]:
    row = {
        "patients": [f"{anatomy}/healthy"], "matrix": 32, "field_t": 9.4, "rodent": {"size_cv": 0.1},
        "protocols": {"p": {"tr_ms": 2000, "te_ms": 15}}, "protocol_of": {anatomy: ["p"]},
    }  # fmt: skip
    return row | over


def test_the_table_is_that_of_the_library():
    library = pytest.importorskip("spectramr_io.rodent")
    human = pytest.importorskip("spectramr_io.scanner_twin").ScannerCondition.snr0
    for anatomy, (species, region) in RODENTS.items():
        library.RodentSpec(species, region)
        assert ANATOMIES[anatomy].snr0 == human * library.GAIN[species]
        assert ANATOMIES[anatomy].late


@pytest.mark.parametrize("anatomy", RODENTS)
@pytest.mark.parametrize("field_t", [7.0, 11.7])
def test_every_animal_is_accepted_at_a_preclinical_field(anatomy, field_t):
    assert ScannerTwinConfigSchema(**rodents(anatomy, field_t=field_t)).rodent.z_mm == 0.0


def test_no_run_has_animals_unasked():
    assert ScannerTwinConfigSchema().rodent is None


@pytest.mark.parametrize(
    ("over", "why"),
    [
        ({"rodent": None}, "declare both or neither"),
        ({"patients": ["brain/healthy"], "protocol_of": {"brain": ["p"]}}, "declare both or neither"),
        ({"patients": ["mouse_brain/tumour"]}, "a rodent has no disease"),
        ({"patients": ["mouse_brain/healthy+tumour"]}, "a rodent has no disease"),
        ({"field_t": 3.0}, "mouse_brain at 3 T.*serves 7"),
        ({"rodent": {"size_cv": 0.1, "z_mm": 11.0}}, "11 mm from its middle.*outside the animal"),
        ({"rodent": {"size_cv": 0.1, "z_mm": [2.0, 1.0]}}, "low < high"),
        ({"rodent": {"size_cv": 0.0}}, "greater than 0"),
        ({"tissue_cv": 0.1}, "tissue_cv, of a human patient"),
        ({"r2_prime": "assumed"}, "r2_prime: assumed, of a human patient"),
        ({"item": "phase_contrast", "phase_contrast": {}}, "rodent is read by item: scan, session"),
        ({"item": "stack", "neighbor_slices": 4, "rodent": {"size_cv": 0.1, "z_mm": 8.0},
          "protocols": {"p": {"tr_ms": 2000, "te_ms": 15}, "q": {"tr_ms": 500, "te_ms": 15}},
          "protocol_of": {"mouse_brain": ["p", "q"]}}, "11.2 mm from its middle"),
        ({"item": "stack", "neighbor_slices": 4, "slice_mm": {"mouse_brain": 3.0},
          "protocols": {"p": {"tr_ms": 2000, "te_ms": 15}, "q": {"tr_ms": 500, "te_ms": 15}},
          "protocol_of": {"mouse_brain": ["p", "q"]}}, "12 mm from its middle"),
    ],
)  # fmt: skip
def test_what_is_refused(over, why):
    with pytest.raises(ValidationError, match=why):
        ScannerTwinConfigSchema(**rodents(**over))


def test_every_option_about_a_human_is_known():
    assert set(_OF_HUMANS) <= set(SWITCH)
