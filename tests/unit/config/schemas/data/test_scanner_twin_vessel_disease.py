"""The diseases and added flows of ``vessel_physics``: off by default, stated when on."""

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.data.scanner_twin_options import stated
from spectramr.config.schemas.data.scanner_twin_vessel_disease import (
    ScannerTwinAneurysmSchema,
    ScannerTwinPlaqueSchema,
    ScannerTwinSwirlSchema,
)
from spectramr.config.schemas.data.scanner_twin_vessel_physics import ScannerTwinVesselPhysicsSchema


def test_no_disease_is_in_a_record_unless_it_is_stated():
    assert stated(ScannerTwinVesselPhysicsSchema(branching=True)) == {"branching": True}
    row = ScannerTwinVesselPhysicsSchema(branching=True, plaque={"lipid": 0.5})
    assert stated(row)["plaque"]["lipid"] == 0.5


@pytest.mark.parametrize(
    ("schema", "row", "message"),
    [
        (ScannerTwinAneurysmSchema, {"part": "basilar", "at_mm": 3}, "together"),
        (ScannerTwinAneurysmSchema, {"part": "basilar", "dome_mm": [5, 4]}, "low <= high"),
        (ScannerTwinAneurysmSchema, {"part": "basilar", "dome_mm": [5, 8], "neck_mm": [3, 6]}, "below"),
        (ScannerTwinAneurysmSchema, {"part": "basilar", "neck_mm": [3, 4]}, "needs dome_mm"),
        (ScannerTwinAneurysmSchema, {"part": "basilar", "vortex": 0}, "adds nothing"),
        (ScannerTwinPlaqueSchema, {"lipid": 0.7, "calcium": 0.4}, "at most 1"),
        (ScannerTwinSwirlSchema, {"vessel": "aorta", "share": 0}, "adds nothing"),
    ],
)  # fmt: skip
def test_a_value_that_means_nothing_is_refused(schema, row, message):
    with pytest.raises(ValidationError, match=message):
        schema(**row)
