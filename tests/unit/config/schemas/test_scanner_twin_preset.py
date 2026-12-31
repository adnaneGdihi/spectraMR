"""The preset's noise level is keyed by the anatomies of the one table."""

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.data.scanner_twin_anatomy import ANATOMIES
from spectramr.config.schemas.data.scanner_twin_preset import ScannerTwinPresetSchema


def test_every_anatomy_of_the_table_can_have_a_noise_level_and_no_other():
    levels = {name: row.snr0 for name, row in ANATOMIES.items()}
    assert ScannerTwinPresetSchema(snr0=levels).snr0 == levels
    with pytest.raises(ValidationError, match="snr0"):
        ScannerTwinPresetSchema(snr0={"elbow": 10.0})
