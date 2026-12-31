"""Refusals of the receiver options of ``data.scanner_twin``."""

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema

EYE = [[[1.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [1.0, 0.0]]]


def _config(coils=None, scanner=None, twin=None, **protocol):
    return ScannerTwinConfigSchema.model_validate(
        {
            "matrix": 64,
            "n_coils": 2,
            "patients": ["brain/healthy"],
            "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15, **protocol}},
            "protocol_of": {"brain": ["t1w"]},
            "scanners": {"a": {"snr0": {"brain": 9}, "coils": coils or {}, **(scanner or {})}},
            **(twin or {}),
        }
    )


def test_the_options_are_accepted():
    coils = {"maps": "espirit", "map_phase": "first_coil", "noise_covariance": EYE,
             "coil_coupling": EYE}  # fmt: skip
    clock = {"clock_jitter_ps": 0.5, "carrier_mhz": 298.0}
    digitiser = {"gain": "per_coil", "coil_gain": [[1, 0], [0, 1]], "cubic": -0.1, **clock}
    _config(coils, {"digitiser": digitiser, "field_t": 7.0, "snr_exponent": 1.6}, acquired_lines=49, echo_shift=-2.75, target_averages=2)


@pytest.mark.parametrize(
    ("coils", "scanner", "protocol", "message"),
    [
        ({"maps": "espirit"}, {}, {}, "map_phase: first_coil"),
        ({"maps_acs_lines": 16}, {}, {}, "maps: espirit alone"),
        ({"noise_covariance": EYE[:1]}, {}, {}, "square"),
        ({"noise_covariance": [[[1.0, 0.0]]]}, {}, {}, "2 rows"),
        ({"noise_covariance": [EYE[0], [[0.5, 0.0], [1.0, 0.0]]]}, {}, {}, "conjugate transpose"),
        ({"noise_covariance": [[[1, 0], [2, 0]], [[2, 0], [1, 0]]]}, {}, {}, "positive definite"),
        ({"noise_covariance": [[[2, 0], [0, 0]], [[0, 0], [2, 0]]]}, {}, {}, "mean diagonal of 1"),
        ({"coil_coupling": EYE[:1]}, {}, {}, "must be square"),
        ({"coil_coupling": [[[1.0, 0.0]]]}, {}, {}, "coil_coupling needs 2 rows"),
        ({"coil_coupling": [[[1, 0], [1, 0]], [[1, 0], [1, 0]]]}, {}, {}, "singular"),
        ({}, {"digitiser": {"coil_gain": [[1, 0]]}}, {}, "coil_gain needs 2 rows"),
        ({}, {"digitiser": {"coil_gain": [[1, 0], [0, 0]]}}, {}, "gain 0"),
        ({}, {"digitiser": {"clock_jitter_ps": 1.0}}, {}, "set together"),
        ({}, {"digitiser": {"carrier_mhz": 128.0}}, {}, "set together"),
        ({}, {"snr_exponent": 1.5}, {}, "read above 3 T"),
        ({"noise_covariance": "committed_m4raw"}, {}, {}, "2 rows"),
        ({}, {}, {"acquired_lines": 65}, "above matrix"),
        ({}, {}, {"acquired_lines": 30, "matrix": 32}, "not simulated with matrix"),
        ({}, {}, {"echo_shift": 1.0, "matrix": 32}, "not simulated with matrix"),
    ],
)
def test_a_combination_without_a_meaning_is_refused(coils, scanner, protocol, message):
    with pytest.raises(ValueError, match=message):
        _config(coils, scanner, **protocol)


@pytest.mark.parametrize(
    ("ranges", "twin", "message"),
    [
        ({}, {}, "needs x or y"),
        ({"y": [3, -3]}, {}, "low <= high"),
        ({"y": [0, 3]}, {"diffusion_tensor": True}, "not simulated with diffusion_tensor"),
    ],
)
def test_a_head_offset_without_a_simulation_is_refused(ranges, twin, message):
    with pytest.raises(ValueError, match=message):
        _config(scanner={"head_offset_mm": ranges}, twin=twin, b_value=1000)
