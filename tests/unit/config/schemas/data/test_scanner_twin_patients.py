"""Protocols and patient classes of ``data.scanner_twin`` refer to what is declared."""

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_generators import GROWN, listed_generators
from spectramr.config.schemas.data.scanner_twin_patients import default_patients


@pytest.mark.parametrize(
    "block,match",
    [
        ({"patients": ["elbow/healthy"]}, "is not brain"),
        ({"protocol_of": {"brain": ["flair"]}}, "names unknown protocols"),
        ({"patients": ["brain/healthy"], "fov_mm": {"knee": 160.0}}, "has no entry in"),
    ],
)
def test_a_reference_to_nothing_is_refused(block, match):
    with pytest.raises(ValueError, match=match):
        ScannerTwinConfigSchema.model_validate(block)


def test_each_config_gets_its_own_list_of_default_patients():
    config = ScannerTwinConfigSchema()
    assert config.patients == default_patients()
    assert config.patients is not ScannerTwinConfigSchema().patients


def test_the_listed_generators_are_named_by_their_path():
    config = ScannerTwinConfigSchema.model_validate(
        {"generators": {"brain/tumour": [{"name": "analytic"}, {"name": "fisher_kpp"}]}}
    )
    assert listed_generators(GROWN)(config) == ["scanner_twin.generators.brain/tumour fisher_kpp"]
    assert listed_generators(("learned",))(config) == []
