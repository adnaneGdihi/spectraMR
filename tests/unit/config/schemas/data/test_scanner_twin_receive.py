"""Refusals, tasks and ranges of ``scanners.*.receive``."""

import pytest

pytest.importorskip("spectramr_io.receive_band", reason="needs a spectramr_io with it")

from spectramr.config.schemas.data.scanner_twin_options import stated
from spectramr.config.schemas.data.scanner_twin_receive import ReceiveSchema, received_of
from tests.unit.config.schemas.data._twin_configs import SE, one_scanner_config

TONE = {"frequency_hz": 1000.0, "strength": 2.0}
SLAB = {
    "item": "volume", "volume": {"partitions": 4},
    "protocols": {"p": {"family": "gradient_echo", "tr_ms": 10, "te_ms": 4.6, "flip_deg": 15}},
}  # fmt: skip


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ({}, "receive is empty"),
        ({"interference": {}}, "interference is empty"),
        ({"echo": {}}, "echo changes nothing"),
    ],
)
def test_a_block_without_a_meaning_is_refused(row, message):
    with pytest.raises(ValueError, match=message):
        ReceiveSchema.model_validate(row)


@pytest.mark.parametrize(
    ("row", "twin", "message"),
    [
        ({"band": {}}, {}, "receive.band: ReceiveBand needs coil_q, filter_hz or both"),
        ({"band": {"filter_hz": 1e4, "detuning_hz": 5.0}}, {}, "needs a coil_q"),
        ({"band": {"coil_q": 50, "filter_order": 0}}, {}, "filter_order"),
        ({"interference": {"lines": [TONE | {"strength": -1}]}}, {}, "must not be negative"),
        ({"interference": {"lines": [TONE | {"coils": [[1, 0]]}]}}, {}, "coils needs 2 factors"),
        ({"interference": {"lines": [TONE | {"frequency_hz": 3e4}]}}, {}, "outside the receive band"),
        ({"interference": {"mains": {"centre_hz": 0, "strength": 1, "decay": 2}}}, {}, "decay in"),
        ({"interference": {"spikes": {"per_second": -1, "strength": 1}}}, {}, "per_second"),
        ({"echo": {"shift": [0, 0, 1]}}, {}, "along z is read by item: volume, not by scan"),
        ({"band": {"coil_q": 50}}, {"protocols": {"p": SE | {"target_averages": 2}}}, "stays white"),
    ],
)  # fmt: skip
def test_what_the_scans_have_no_use_for_is_refused(row, twin, message):
    with pytest.raises(ValueError, match=message):
        one_scanner_config({"receive": row}, **twin)


def test_a_moving_body_has_a_centred_echo():
    body = {"patients": ["abdomen/healthy"], "protocol_of": {"abdomen": ["p"]},
            "physiology": {"heartbeat": False}}  # fmt: skip
    scanner = {"snr0": {"abdomen": 9}, "receive": {"echo": {"random_phase": "scan"}}}
    with pytest.raises(ValueError, match="echo is not simulated with physiology"):
        one_scanner_config(scanner, **body)
    assert one_scanner_config(scanner | {"receive": {"band": {"coil_q": 50}}}, **body)


def test_the_blocks_are_the_objects_of_the_library():
    row = ReceiveSchema.model_validate({
        "band": {"coil_q": 50, "filter_hz": 2e4, "signal": True},
        "interference": {"lines": [TONE], "mains": {"centre_hz": 200, "strength": 1, "harmonics": 1},
                         "spikes": {"per_second": 5, "strength": 9}},
        "echo": {"shift": [3, 0, 0], "random_phase": "repeat"},
    })  # fmt: skip
    found = received_of(row)
    assert (found.band.coil_q, found.band.filter_hz, found.band.signal) == (50, 2e4, True)
    assert [line.frequency_hz for line in found.interference.lines] == [1000, 150, 200, 250]
    assert found.interference.spikes.strength == 9
    assert found.echo.shift == (3, 0, 0) and found.echo.per_repeat
    assert one_scanner_config({"receive": {"echo": {"shift": [0, 0, 1]}}}, **SLAB)


@pytest.mark.parametrize(
    ("row", "task"),
    [
        ({"interference": {"lines": [TONE]}}, "artefacts"),
        ({"echo": {"random_phase": "scan"}}, "echo"),
        ({"band": {"coil_q": 50, "signal": True}}, "receive_band"),
    ],
)
def test_each_is_a_degradation_to_correct(row, task):
    with pytest.raises(ValueError, match=rf"puts \['{task}'\] in the input"):
        one_scanner_config({"receive": row}, corrects=["noise"])
    assert one_scanner_config({"receive": row}, corrects=["noise", task])


def test_a_band_that_colours_the_noise_alone_is_part_of_the_noise():
    assert one_scanner_config({"receive": {"band": {"coil_q": 50}}}, corrects=["noise"])


@pytest.mark.parametrize(
    ("draw", "receive", "message"),
    [
        ({"coil_q": [20, 60]}, None, "needs receive.band.coil_q"),
        ({"coil_q": [20, 40]}, {"band": {"coil_q": 50}}, "must be in the range"),
        ({"interference_factor": [0, 2]}, None, "needs receive.interference"),
        ({"interference_shift_hz": [0, 9]},
         {"interference": {"spikes": {"per_second": 1, "strength": 1}}}, "lines or mains"),
        ({"interference_shift_hz": [0, 3e4]}, {"interference": {"lines": [TONE]}}, "outside the"),
        ({"echo_shift_factor": [0, 2]}, {"echo": {"random_phase": "scan"}}, "receive.echo.shift"),
        ({"gradient_scale_factor": [0, 2]}, None, "needs errors.gradient_scale_error"),
    ],
)  # fmt: skip
def test_a_range_needs_what_it_draws(draw, receive, message):
    with pytest.raises(ValueError, match=message):
        one_scanner_config({"draw": draw, "receive": receive})


def test_an_unset_block_and_its_ranges_are_not_stated():
    row = stated(one_scanner_config({"draw": {"snr0_factor": [0.5, 2.0]}}))["scanners"]["a"]
    assert not {"receive", "session_drift", "snr_preset"} & set(row)
    assert not {
        n for n in row["draw"] if n.startswith(("coil_q", "interference", "echo", "gradient"))
    }
