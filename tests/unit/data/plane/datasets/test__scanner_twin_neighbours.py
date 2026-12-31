"""The contiguous slices of one patient. SIMULATED."""

import pytest
import torch

pytest.importorskip("spectramr_io.published_values")

from spectramr.data.plane.datasets._scanner_twin_neighbours import render_slab
from tests.unit.data.plane.datasets._twin_items import twin_scanner

BRAIN = "brain/healthy"
GRID = {"slices": 3, "slice_mm": 5.0, "field_t": 3.0}


def test_the_middle_slice_is_the_patient_and_its_neighbours_are_others():
    scanner = twin_scanner(BRAIN, "stack", matrix=32)
    low, middle, high = render_slab(scanner, BRAIN, 3, **GRID)
    assert torch.equal(middle.pd, scanner.render(BRAIN, 3, None, "a").pd)
    assert not torch.equal(low.pd, middle.pd) and not torch.equal(high.pd, middle.pd)


METAL = {"kind": "hip", "at_mm": [0, 0, 0]}


@pytest.mark.parametrize(
    ("patient", "asked", "keys"),
    [
        (BRAIN, {"magnetic_tissue": {"iron": {}}}, {"iron_load"}),
        ("abdomen/healthy", {"published_values": ["tissue"]}, {"published"}),
        (BRAIN, {"implants": {BRAIN: METAL}}, {"implant_row", "implants"}),
    ],
)
def test_an_option_of_the_tissue_reaches_every_slice(patient, asked, keys):
    layers = render_slab(twin_scanner(patient, "stack", matrix=32, **asked), patient, 3, **GRID)
    plain = render_slab(twin_scanner(patient, "stack", matrix=32), patient, 3, **GRID)
    for layer, without in zip(layers, plain, strict=True):
        assert layer.record.keys() - without.record.keys() == keys
