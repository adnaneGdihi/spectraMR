"""``matrix`` and ``fov_mm`` as ``[y, x]``: one spelling for a square, refusals by name otherwise."""

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_grid import default_fields_of_view, slice_of

T1W = {"protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}}, "protocol_of": {"brain": ["t1w"]}}


def _config(**given):
    return ScannerTwinConfigSchema.model_validate({"patients": ["brain/healthy"], **T1W, **given})


def test_a_square_pair_is_the_number():
    pairs = _config(matrix=[64, 64], fov_mm={"brain": [240, 240]})
    assert pairs.model_dump() == _config(matrix=64, fov_mm={"brain": 240}).model_dump()


def test_a_rectangle_is_kept():
    config = _config(matrix=[64, 80], fov_mm={"brain": [192, 240]})
    assert config.matrix == (64, 80) and config.fov_mm["brain"] == (192.0, 240.0)


@pytest.mark.parametrize(
    "given,match",
    [
        ({"matrix": [64, 81]}, "even and at least 16"),
        ({"matrix": [64, 80], "item": "stack", "neighbor_slices": 1}, "item: stack"),
        ({"matrix": [64, 80], "susceptibility": True}, "susceptibility"),
        ({"matrix": [64, 80], "phase_encode_axis": -1}, "phase_encode_axis"),
    ],
)
def test_what_a_rectangle_is_not_simulated_with_is_refused(given, match):
    with pytest.raises(ValueError, match=match):
        _config(**given)


def test_every_anatomy_has_a_default_field_of_view():
    given = _config().fov_mm
    assert given == default_fields_of_view() and given["brain"] == 224.0


def test_the_thickness_of_a_slice_is_the_configs_or_the_anatomys():
    assert slice_of(_config(slice_mm={"brain": 0.8}), "brain") == 0.8
    assert slice_of(_config(), "brain") == 5.0
    assert _config().model_dump(exclude_none=True).keys().isdisjoint({"slice_mm"})


@pytest.mark.parametrize(
    "given,match",
    [
        ({"slice_mm": {"brain": 0.0}}, "slice_mm must be positive"),
        ({"slice_mm": {"brain": float("nan")}}, "slice_mm must be positive"),
        ({"slice_mm": {"knee": 1.0}}, "without patients.*knee"),
    ],
)
def test_a_thickness_that_nothing_reads_is_refused(given, match):
    with pytest.raises(ValueError, match=match):
        _config(**given)
