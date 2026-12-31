"""Coil counts that differ between the scanners of a run."""

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_coils import coil_count, coil_counts_differ

SNR = {"brain": 6.0, "knee": 6.0}


def _config(**scanners):
    return ScannerTwinConfigSchema.model_validate(
        {"n_coils": 8, "scanners": {k: {"snr0": SNR, **v} for k, v in scanners.items()}}
    )


def test_a_scanner_without_a_count_has_the_runs():
    config = _config(a={}, b={"n_coils": 1})
    assert (coil_count(config, "a"), coil_count(config, "b")) == (8, 1)
    assert coil_counts_differ(config) and not coil_counts_differ(_config(a={"n_coils": 8}))


def test_a_scanner_cannot_have_more_coils_than_the_run():
    with pytest.raises(ValueError, match=r"scanners\.a\.n_coils 16 is above"):
        _config(a={"n_coils": 16})
    with pytest.raises(ValueError, match="greater than or equal to 1"):
        _config(a={"n_coils": 0})


RING = {"coils": {"kind": "loop_ring"}}
HIGH = {"coils": {"kind": "loop_ring", "high_field_kind": "dielectric"}}


def _drawn(low, high):
    return {"field_t": 1.0, "draw": {"field_t": {"low": low, "high": high}}}


@pytest.mark.parametrize(
    "scanner, message",
    [
        (RING, "loop_ring is not a coil at 3 T"),  # the field of the run
        (RING | {"field_t": 1.6}, "loop_ring is not a coil at 1.6 T"),
        (RING | _drawn(0.5, 3.0), "loop_ring is not a coil at 3 T"),
        ({"b0_axis": "x", "coils": {"kind": "solenoid"}} | _drawn(0.5, 3.0), "solenoid is not a coil at 3 T"),
        ({"coils": {"kind": "dielectric"}, "field_t": 1.5}, "dielectric is not a coil at 1.5 T"),
        (HIGH | _drawn(0.5, 14.0), "dielectric is not a coil at 14 T: .*11.7"),
        (HIGH | {"field_t": 1.0}, "high_field_kind is read by"),
    ],
)
def test_a_coil_that_the_library_does_not_make_at_a_field_is_refused_at_load(scanner, message):
    pytest.importorskip("spectramr_io.scanner_fields")
    with pytest.raises(ValueError, match=rf"scanners\.b\.coils.*{message}"):
        _config(a={}, b=scanner)  # every scanner is asked, not the first


def test_coils_that_exist_at_every_field_are_taken_and_the_limit_is_the_librarys(monkeypatch):
    fields = pytest.importorskip("spectramr_io.scanner_fields")
    _config(
        a=RING | _drawn(0.3, 1.5), b=HIGH | _drawn(0.5, 7.0), c={"coils": {"kind": "dielectric"}}
    )
    monkeypatch.setattr(fields, "MAX_FIELD_T", 3.5)
    _config(a=RING)
