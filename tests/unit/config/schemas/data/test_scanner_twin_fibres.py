"""``data.scanner_twin.fibres``: its values and what a run may not combine it with."""

import pytest
from pydantic import ValidationError

from tests.unit.data.plane.datasets._twin_items import twin_config

DWI = {"p": {"tr_ms": 4000, "te_ms": 90, "b_value": 1000}}


@pytest.mark.parametrize(
    ("patient", "over", "message"),
    [
        ("brain/healthy", {"protocols": {"p": {"tr_ms": 500, "te_ms": 15}}}, "diffusion-weighted"),
        ("brain/healthy", {"diffusion_tensor": True}, "declare one"),
        ("abdomen/healthy", {}, "anatomical is that of a brain"),
        ("brain/healthy", {"fibres": {"axon_radius_um": 3}}, "go with pulses_ms"),
        ("brain/healthy", {"fibres": {"pulses_ms": [20, 40]}}, "go with pulses_ms"),
        (
            "brain/healthy",
            {"fibres": {"axon_radius_um": 3, "pulses_ms": [40, 60]}},
            "do not fit in te_ms 90 of p",
        ),
        ("brain/healthy", {"fibres": {"populations": 4}}, "populations"),
        ("brain/healthy", {"scanner": {"head_offset_mm": {"y": [0, 5]}}}, "or fibres"),
        ("brain/healthy", {"phase_encode_axis": -1}, "scanner_twin.fibres"),
    ],
)
def test_what_fibres_do_not_go_with_is_refused(patient, over, message):
    with pytest.raises(ValidationError, match=message):
        twin_config(patient, **{"protocols": DWI, "fibres": {}} | over)


def test_fibres_read_the_trace_axis():
    trace = {"p": DWI["p"] | {"b_axis": "trace"}}
    assert twin_config("brain/healthy", protocols=trace, fibres={}).fibres.populations == 3
    with pytest.raises(ValidationError, match="or fibres"):
        twin_config("brain/healthy", protocols=trace)
