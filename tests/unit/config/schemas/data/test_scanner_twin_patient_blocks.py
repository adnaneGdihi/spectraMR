"""The blocks about a patient are exposed by the package, frozen, and refuse unknown keys."""

import pytest

from spectramr.config.schemas import data
from spectramr.config.schemas.data import scanner_twin_patient_blocks as blocks


@pytest.mark.parametrize("name", blocks.__all__)
def test_the_package_exposes_the_block(name):
    block = getattr(blocks, name)
    assert getattr(data, name) is block
    assert block.model_config["extra"] == "forbid" and block.model_config["frozen"]
