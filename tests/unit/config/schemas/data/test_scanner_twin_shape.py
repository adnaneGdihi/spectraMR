"""``data.scanner_twin.protocols``: gradient limits, pulses and the image of a trajectory."""

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_options import options_set, stated
from spectramr.config.schemas.data.scanner_twin_protocol import ScannerTwinProtocolSchema

SPOKES = {"family": "radial", "tr_ms": 10, "te_ms": 4, "flip_deg": 15}
SPIRAL = SPOKES | {"family": "spiral", "interleaves": 16}


def _config(row, preset=None, **twin):
    return ScannerTwinConfigSchema(
        patients=["brain/healthy"],
        protocols={"g": row},
        protocol_of={"brain": ["g"]},
        scanners={"a": {"snr0": {"brain": 9.0}} | (preset or {})},
        **twin,
    )


def test_the_writer_gets_the_options_that_were_set_and_no_other():
    assert ScannerTwinProtocolSchema(**SPOKES).options() == {
        "tr_ms": 10,
        "te_ms": 4,
        "flip_deg": 15,
    }
    row = ScannerTwinProtocolSchema(**SPIRAL, max_slew_t_m_s=90, rf_spoil_deg=0)
    assert row.options()["max_slew_t_m_s"] == 90 and row.options()["rf_spoil_deg"] == 0
    assert options_set(row, "sequence") == {
        "max_slew_t_m_s": 90, "rf_spoil_deg": 0, "interleaves": 16,
    }  # fmt: skip


def test_a_protocol_without_these_options_has_the_digest_it_had():
    plain = stated(ScannerTwinProtocolSchema(tr_ms=500, te_ms=15))
    assert not {"spokes", "golden_angle", "half_spokes", "interleaves", "pulse_ms"} & set(plain)


@pytest.mark.parametrize(
    ("row", "preset", "twin", "named"),
    [
        (SPOKES | {"acquired_lines": 96}, {}, {}, "acquired_lines"),
        (SPOKES | {"echo_shift": 1.0}, {}, {}, "echo_shift"),
        (SPIRAL, {}, {"phase_encode_axis": -1}, "phase_encode_axis"),
        (SPIRAL, {}, {"matrix": (128, 96), "fov_mm": {"brain": (224, 168)}}, "not square"),
        (SPOKES, {"artefacts": {"spike": 0.1}}, {}, "artefacts"),
        (SPOKES, {"coils": {"maps": "espirit"}}, {}, "espirit"),
        (SPOKES, {"acceleration": 2.5}, {}, "one whole number"),
        (SPOKES, {"draw": {"acceleration": (2, 6)}}, {}, "one whole number"),
        (SPIRAL | {"interleaves": 3}, {}, {}, "leaves no interleave"),
        (SPOKES | {"interleaves": 3}, {}, {}, "does not read"),
        ({"tr_ms": 500, "te_ms": 15, "recon": "least_squares"}, {}, {}, "does not read.*recon"),
        (SPOKES | {"recon": "sense"}, {}, {}, "gridding.*least_squares"),
        ({"file": "a.seq", "max_grad_mt_m": 30}, {}, {}, "does not read"),
    ],
)
def test_what_a_trajectory_does_not_read_is_refused_by_name(row, preset, twin, named):
    with pytest.raises(ValueError, match=named):
        _config(row, preset, **twin)


def test_a_scan_takes_one_and_a_volume_does_not():
    _config(SPOKES, {"acceleration": 4.0, "line_pattern": "equispaced"})
    with pytest.raises(ValueError, match=r"g\.family is read by .*, not by volume"):
        _config(SPOKES, item="volume", volume={})


def test_the_reconstruction_of_the_input_is_recorded_and_no_option_of_the_writer():
    row = ScannerTwinProtocolSchema(**SPOKES, recon="least_squares")
    assert "recon" not in row.options() and "recon" not in stated(ScannerTwinProtocolSchema(**SPOKES))
    assert options_set(row, "sequence") == {"recon": "least_squares"}
