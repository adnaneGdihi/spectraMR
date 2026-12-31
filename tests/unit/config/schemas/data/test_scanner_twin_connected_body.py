"""``scanner_twin.connected_body`` is refused where no patient reads it or one anatomy alone is meant."""

import pytest
from spectramr_io.connected_body import INSTEAD, PLANES, STATIONS

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_connected_body import (
    _INSTEAD,
    BODY_CLASSES,
    ConnectedBodySchema,
    person_classes,
)
from spectramr.config.schemas.data.scanner_twin_options import stated

HEALTHY, DISEASED = BODY_CLASSES


def _config(patient=HEALTHY, **over):
    row = {
        "patients": [patient], "connected_body": {}, "protocol_of": {"connected_body": ["p"]},
        "protocols": {"p": {"family": "gradient_echo", "tr_ms": 8.0, "te_ms": 3.0, "flip_deg": 12}},
        "scanners": {"a": {"snr0": {"connected_body": 6.0}}},
    }  # fmt: skip
    return ScannerTwinConfigSchema.model_validate(row | over)


def test_a_body_has_the_anatomies_of_the_library():
    found = person_classes(_config(HEALTHY, connected_body={}))
    assert {p.split("/")[0] for p in found} == {s.anatomy for s in STATIONS}
    ill = person_classes(_config(DISEASED, connected_body={"parts": ["heart/infarct/chronic"]}))
    assert "heart/infarct/chronic" in ill
    assert not {"heart/healthy", "thorax/healthy"} & set(ill)
    assert {name: other for name, (other, _) in INSTEAD.items()} == _INSTEAD
    woman = person_classes(
        _config(DISEASED, connected_body={"parts": ["brain/tumour", "female_pelvis/healthy"]})
    )
    assert "female_pelvis/healthy" in woman and "prostate/healthy" not in woman
    planes = ConnectedBodySchema.model_json_schema()["properties"]["plane"]["enum"]
    assert set(planes) == set(PLANES)


@pytest.mark.parametrize(
    ("patient", "over", "match"),
    [
        (HEALTHY, {"connected_body": None}, "declare both or neither"),
        ("connected_body/tumour", {}, "name diseases in parts"),
        (DISEASED, {}, "parts are the diseases"),
        (HEALTHY, {"connected_body": {"parts": ["brain/tumour"]}}, "parts are the diseases"),
        (
            DISEASED,
            {"connected_body": {"parts": ["brain/tumour", "brain/stroke/acute"]}},
            "names an anatomy twice",
        ),
        (DISEASED, {"connected_body": {"parts": ["knee/cartilage_damage"]}}, "no place in a body"),
        (
            DISEASED,
            {"connected_body": {"parts": ["heart/infarct/chronic", "thorax/pneumonia"]}},
            "takes the place of the thorax",
        ),
        (
            DISEASED,
            {"connected_body": {"parts": ["prostate/cancer", "female_pelvis/fibroid"]}},
            "takes the place of the prostate",
        ),
        (DISEASED, {"connected_body": {"parts": ["brain/healthy"]}}, "not named is healthy"),
        (
            DISEASED,
            {"connected_body": {"parts": ["female_pelvis/healthy"]}},
            "parts are the diseases",
        ),
        (
            HEALTHY,
            {"connected_body": {}, "patient_options": {"age_years": [30, 60], "sex": "female"}},
            "the pelvis of the body male",
        ),
        (
            HEALTHY,
            {
                "connected_body": {"parts": ["female_pelvis/healthy"]},
                "patient_options": {"age_years": [30, 60], "sex": "male"},
            },
            "the pelvis of the body female",
        ),
        (HEALTHY, {"susceptibility": True}, "acts on one anatomy"),
        (HEALTHY, {"patients_draw": {"slice_z_mm": [0, 10]}}, "acts on one anatomy"),
    ],
)
def test_what_a_body_does_not_serve_is_refused(patient, over, match):
    with pytest.raises(ValueError, match=match):
        _config(patient, **over)


def test_diseases_that_act_on_each_other_are_not_offered():
    parts = {"parts": ["brain/tumour+multiple_sclerosis"]}
    with pytest.raises(ValueError, match="interaction"):
        _config(DISEASED, connected_body=parts, patient_options={"interaction": "combined"})


def test_a_config_without_it_states_nothing():
    plain = stated(ScannerTwinConfigSchema())
    assert "connected_body" not in plain and "connected_body" not in plain["fov_mm"]
