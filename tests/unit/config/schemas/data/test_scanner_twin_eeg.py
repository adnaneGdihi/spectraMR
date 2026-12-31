"""``data.scanner_twin.functional.eeg``: what it takes and refuses. SIMULATED."""

from typing import Any

import pytest

pytest.importorskip("spectramr_io.eeg_fmri", reason="needs a spectramr_io with EEG")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_eeg import ScannerTwinEegSchema
from spectramr.config.schemas.data.scanner_twin_functional import ScannerTwinFunctionalSchema
from spectramr.config.schemas.data.scanner_twin_options import LATE

EPI = {"family": "echo_planar", "tr_ms": 2000, "te_ms": 30, "flip_deg": 77}
GRE = {"family": "gradient_echo", "tr_ms": 40, "te_ms": 30, "flip_deg": 15}


def _config(eeg: Any, protocol: Any = EPI, **functional: Any) -> ScannerTwinConfigSchema:
    return ScannerTwinConfigSchema(
        item="series", matrix=32, patients=["brain/healthy"], protocols={"bold": protocol},
        protocol_of={"brain": ["bold"]}, corrects=["noise"],
        scanners={"a": {"snr0": {"brain": 50.0}, "acceleration": 1.0}},
        functional={"volumes": 32, "eeg": eeg} | functional,
    )  # fmt: skip


def test_the_block_is_off_and_late_and_states_only_what_is_given():
    field = ScannerTwinFunctionalSchema.model_fields["eeg"]
    assert field.default is None and field.json_schema_extra == LATE
    assert ScannerTwinEegSchema().setup() == {}
    assert ScannerTwinEegSchema(alpha_uv=(10, 30), rr_ms=900).setup() == {"alpha_uv": (10, 30)}


EVENTS = {"kind": "events", "conditions": 2, "duration_s": 2.0, "gap_s": [3.0, 5.0]}


@pytest.mark.parametrize(
    ("eeg", "more", "message"),
    [
        ({}, {"paradigm": {"kind": "rest"}}, "eeg needs a task"),
        ({"condition": 1}, {}, "condition: 1, and the paradigm has 1"),
        ({"condition": 2}, {"paradigm": EVENTS}, "the paradigm has 2"),
        ({}, {"protocol": GRE}, "needs an echo_planar protocol"),
        ({"electrodes": 3}, {}, "Extra inputs"),
    ],
)
def test_what_the_library_does_not_record_is_refused(eeg, more, message):
    with pytest.raises(ValueError, match=message):
        _config(eeg, **more)


def test_a_condition_of_the_paradigm_is_taken():
    assert _config({"condition": 1}, paradigm=EVENTS).functional is not None
