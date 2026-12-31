"""Which scanner errors only the input scan has, and what a per-item draw may scale."""

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.data.scanner_twin_errors import ScannerTwinErrorsSchema


@pytest.mark.parametrize(
    ("errors", "input_only"),
    [
        ({}, False),
        ({"slice_profile": "sinc"}, False),
        ({"gradient_delay_us": [2.0, 0.0, 0.0]}, True),
        ({"eddy": [[0.01, 5.0]]}, True),
        ({"motion": {"kind": "drift", "translation_mm": 1.0}}, True),
        ({"gradient_nonlinearity": {"z": {"z3": 2.0}}}, True),
    ],
)
def test_the_slice_profile_alone_is_shared_with_the_target(errors, input_only):
    assert ScannerTwinErrorsSchema(**errors).input_only is input_only


def test_a_draw_cannot_scale_an_error_that_is_not_set():
    draw = {"scales": {"brain": {"motion": [0.5, 2.0]}}}
    with pytest.raises(ValidationError, match="motion"):
        ScannerTwinErrorsSchema(eddy=[(0.01, 5.0)], draw=draw)
