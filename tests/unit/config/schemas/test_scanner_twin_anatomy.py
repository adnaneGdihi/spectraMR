"""The anatomy table is the one list the scanner twin's config reads."""

from typing import Any

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_anatomy import ANATOMIES


def test_the_defaults_come_from_the_table():
    config = ScannerTwinConfigSchema()
    assert config.fov_mm == {name: row.fov_mm for name, row in ANATOMIES.items()}
    for anatomy, names in config.protocol_of.items():
        assert names == list(ANATOMIES[anatomy].protocols)
    assert {p.split("/")[0] for p in config.patients} == {"brain", "knee"}


@pytest.mark.parametrize("field", ["patients", "fov_mm", "snr0"])
def test_an_anatomy_outside_the_table_is_refused(field):
    given: dict[str, Any] = {
        "patients": {"patients": ["elbow/healthy"]},
        "fov_mm": {"fov_mm": {"elbow": 100.0}},
        "snr0": {"scanners": {"a": {"snr0": {"elbow": 10.0}}}},
    }[field]
    with pytest.raises(ValidationError, match="brain"):
        ScannerTwinConfigSchema(**given)
