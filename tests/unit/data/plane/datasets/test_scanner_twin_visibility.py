"""The lesion's visibility per protocol. SIMULATED."""

import pytest

pytest.importorskip("spectramr_io.sequence_encoding", reason="needs a spectramr_io with sequences")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_visibility import protocol_visibility


def _scanner(snr0, protocol=None, **preset):
    config = ScannerTwinConfigSchema(
        matrix=32,
        patients=["brain/tumour", "brain/healthy"],
        protocols={"p": protocol or {"tr_ms": 4000, "te_ms": 90, "fat_suppression": 0.9}},
        protocol_of={"brain": ["p"]},
        scanners={"a": {"snr0": {"brain": snr0}, **preset}},
    )
    return TwinScanner(config, serves_kspace=False)


def test_the_ratio_is_given_per_protocol_and_grows_with_the_snr():
    quiet, noisy = _scanner(40.0), _scanner(10.0)
    maps = quiet.render("brain/tumour", 3)
    found = protocol_visibility(quiet, "brain/tumour", maps)
    assert list(found) == ["p"] and found == quiet.visibility("brain/tumour", maps)
    weaker = protocol_visibility(noisy, "brain/tumour", maps)
    assert found["p"] == pytest.approx(4 * weaker["p"], rel=1e-3)


def test_a_patient_without_a_lesion_has_none():
    scanner = _scanner(10.0)
    assert scanner.visibility("brain/healthy", scanner.render("brain/healthy", 3)) == {}


def test_a_noise_level_measured_at_low_field_is_used_as_it_is():
    low = _scanner(0.7, field_t=0.0466, snr0_field_t=0.0466)
    carried_down = _scanner(0.7, field_t=0.0466)
    maps = low.render("brain/tumour", 3, None, "a")
    found = protocol_visibility(low, "brain/tumour", maps)["p"]
    assert found > 100 * protocol_visibility(carried_down, "brain/tumour", maps)["p"]


def test_a_protocol_the_engine_plays_has_a_ratio_too():
    echo = {"family": "gradient_echo", "tr_ms": 60, "te_ms": 5, "flip_deg": 20, "dummies": 4}
    quiet, noisy = _scanner(40.0, echo), _scanner(10.0, echo)
    maps = quiet.render("brain/tumour", 3)
    found, weaker = (s.visibility("brain/tumour", maps)["p"] for s in (quiet, noisy))
    assert found != 0 and found == pytest.approx(4 * weaker, rel=1e-3)
