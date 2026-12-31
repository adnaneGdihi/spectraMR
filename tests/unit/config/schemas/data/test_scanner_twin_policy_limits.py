"""What the scan policies refuse of ``data.scanner_twin``."""

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_policy_limits import refuse_for_scan_agent

SNR = {"brain": 6.0, "knee": 6.0}


def _config(**scanner):
    return ScannerTwinConfigSchema.model_validate({"scanners": {"a": {"snr0": SNR, **scanner}}})


def test_a_run_of_one_shape_is_accepted():
    refuse_for_scan_agent(None)
    refuse_for_scan_agent(_config())


def test_coil_counts_that_differ_are_refused_by_name():
    with pytest.raises(
        ValueError, match=r"scan_agent does not read data.scanner_twin.scanners.\*.n_coils"
    ):
        refuse_for_scan_agent(_config(n_coils=1))


def test_a_drift_over_a_session_is_refused():
    pytest.importorskip("spectramr_io.scanner_session")
    twin = ScannerTwinConfigSchema.model_validate(
        {
            "item": "session",
            "patients": ["brain/healthy"],
            "protocol_of": {"brain": ["t1w", "dwi_b0"]},
            "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}, "dwi_b0": {"tr_ms": 4000, "te_ms": 90}},
            "scanners": {
                "a": {"snr0": SNR, "session_drift": {"ppm_walk": 1.0, "minutes_apart": 5.0}}
            },
        }
    )
    with pytest.raises(ValueError, match=r"scanners.\*.session_drift"):
        refuse_for_scan_agent(twin)
