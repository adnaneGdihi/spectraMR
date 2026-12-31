"""The options about a patient: every one names real item kinds, and is off in a plain twin."""

import pytest

from spectramr.config.schemas.data.scanner_twin_kinds import ITEM_KINDS, ITEM_OPTIONS
from spectramr.config.schemas.data.scanner_twin_patient_kinds import PATIENT_ROWS
from tests.unit.data.plane.datasets._twin_items import twin_config


@pytest.mark.parametrize("option", PATIENT_ROWS)
def test_a_row_is_read_by_its_kinds_and_off_by_default(option):
    kinds, used = PATIENT_ROWS[option]
    assert set(kinds.split()) <= set(ITEM_KINDS)
    assert set(ITEM_OPTIONS[option].kinds) == set(kinds.split())
    assert used(twin_config("brain/healthy")) == []
