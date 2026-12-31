"""``data.scanner_twin.geometry_check``: which phantoms fit."""

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_geometry import GeometryCheckSchema, vial_places
from spectramr.config.schemas.data.scanner_twin_options import stated


def _config(row, **twin):
    base = {
        "patients": ["brain/healthy"], "protocol_of": {"brain": ["t1w"]},
        "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}}, "fov_mm": {"brain": 220.0},
        "scanners": {"a": {"snr0": {"brain": 9}}}, "geometry_check": row,
    }  # fmt: skip
    return ScannerTwinConfigSchema.model_validate(base | twin)


def test_the_vials_lie_about_the_isocentre_with_room_around_them():
    places = vial_places(GeometryCheckSchema(), (220.0, 140.0))
    assert len(places) == 5 * 3 and (0, 0) in places
    assert max(abs(y) for y, _ in places) == 80 and max(abs(x) for _, x in places) == 40


@pytest.mark.parametrize(
    ("row", "more", "message"),
    [
        ({"spacing_mm": 20}, {}, "3 radius_mm"),
        ({"spacing_mm": 95}, {}, "3 x 3 vials do not fit"),
        ({}, {"matrix": 32}, "1.5 pixels of brain"),
        ({}, {"item": "stack", "neighbors": 1, "geometry_check": {"spacing": 1}}, "Extra inputs"),
        ({}, {"item": "volume", "volume": {}, "protocols": {"t1w": {
            "family": "gradient_echo", "tr_ms": 10, "te_ms": 4, "flip_deg": 9}}}, "geometry_check"),
    ],
)  # fmt: skip
def test_a_phantom_that_cannot_be_measured_is_refused(row, more, message):
    with pytest.raises(ValueError, match=message):
        _config(row, **more)


def test_it_is_off_by_default():
    assert "geometry_check" not in stated(ScannerTwinConfigSchema())
