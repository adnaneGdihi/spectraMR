"""``data.scanner_twin.sequence_limits``: what is read, and what the kinds refuse."""

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_limits import SequenceLimitsSchema
from spectramr.config.schemas.data.scanner_twin_options import stated

_AXIS = {
    "tau_ms": [0.2, 0.03, 3],
    "weights": [0.4, 0.1, 0.5],
    "stim_limit_t_m_s": 30,
    "g_scale": 0.3,
}


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ({}, "limits nothing"),
        ({"window_s": 5}, "limits nothing"),
        ({"b1_ut": 20, "window_s": 5}, r"does not read \['window_s'\]"),
        ({"b1_ut": 20, "mode": "first_level"}, r"does not read \['mode'\]"),
        ({"pns_percent": 80, "hardware": {"x": _AXIS}}, "needs x, y and z"),
        ({"pns_percent": 80, "reach_m": 0.5, "hardware": dict.fromkeys("xyz", _AXIS)}, "reach_m"),
    ],
)
def test_what_is_not_read_is_refused(row, message):
    with pytest.raises(ValueError, match=message):
        SequenceLimitsSchema(**row)


def test_the_limits_are_off_by_default_and_stated_when_set():
    assert "sequence_limits" not in stated(ScannerTwinConfigSchema())
    config = ScannerTwinConfigSchema(sequence_limits={"b1_ut": 20})
    assert stated(config)["sequence_limits"]["b1_ut"] == 20
