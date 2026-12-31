"""The ranges an item draws from: what is refused, and the keys a config draws."""

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_draw import drawn_timings, drawn_values

TRAIN = {"family": "fast_spin_echo", "tr_ms": 4000, "echo_train": 16, "echo_spacing_ms": 10}


def _config(scanner=None, protocol=None, **knobs):
    return ScannerTwinConfigSchema(
        matrix=32,
        patients=["brain/tumour"],
        protocols={"p": {"tr_ms": 500, "te_ms": 20} | (protocol or {})},
        protocol_of={"brain": ["p"]},
        scanners={"a": {"snr0": {"brain": 20.0}} | (scanner or {})},
        **knobs,
    )


def test_the_drawn_keys_are_listed_by_their_yaml_path():
    assert drawn_values(_config()) == []
    config = _config(
        {"draw": {"b0_hz_max": (10, 60)}, "coils": {"redraw": "item"}},
        {"draw": {"te_ms": (10.0, 30.0)}},
        patients_draw={"severity": (0.3, 1.0)},
    )
    assert set(drawn_values(config)) == {
        f"scanner_twin.{key}"
        for key in (
            "protocols.p.draw",
            "scanners.a.draw",
            "scanners.a.coils.redraw",
            "patients_draw",
        )
    }
    assert drawn_timings(config) == ["p"]


@pytest.mark.parametrize(
    "bad,match",
    [
        ({"scanner": {"draw": {"b0_hz_max": (60, 10)}}}, "b0_hz_max"),
        ({"scanner": {"draw": {"offset_mm": (0, 10)}}}, "offset_mm"),
        ({"scanner": {"coils": {"kind": "loop_ring", "vary": {"turn_deg": (0, 10)}}}}, "redraw"),
        ({"protocol": {"draw": {"flip_deg": (10, 30)}}}, "flip_deg"),
        ({"patients_draw": {"territory": ["nowhere"]}}, "territory"),
        (
            {
                "scanner": {
                    "acceleration": 1.5,
                    "draw": {"acceleration": (1.2, 1.8), "line_pattern": ["random", "equispaced"]},
                }
            },
            "whole acceleration",
        ),
        (
            {"scanner": {"acceleration": 2.5, "draw": {"line_pattern": ["random", "equispaced"]}}},
            "whole acceleration",
        ),
        (
            {
                "protocol": TRAIN
                | {"te_ms": 80, "draw": {"te_ms": (76.0, 84.0), "echo_spacing_ms": (8.0, 10.0)}}
            },
            "misses an echo",
        ),
        ({"protocol": TRAIN | {"te_ms": 82, "draw": {"te_ms": (81.0, 84.0)}}}, "misses an echo"),
    ],
)
def test_a_range_nothing_reads_is_refused(bad, match):
    with pytest.raises(ValueError, match=match):
        _config(**bad)
