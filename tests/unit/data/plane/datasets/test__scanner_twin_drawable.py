"""A protocol that cannot be written is refused when the scanner is made. All data is SIMULATED."""

import pytest

from spectramr.config.schemas.data.scanner_twin_kinds import ITEM_KINDS
from spectramr.data.plane.datasets._scanner_twin_drawable import slice_of
from tests.unit.data.plane.datasets._twin_items import GRE, KINDS, twin_config, twin_scanner

SPIN = {"family": "spin_echo", "tr_ms": 500, "te_ms": 15}


@pytest.mark.parametrize("row", [GRE, SPIN])
@pytest.mark.parametrize("own", [{}, {"matrix": 32}])
def test_an_echo_time_too_short_for_the_readout_stops_the_load_by_name(row, own):
    protocols = {"p": row | own}
    with pytest.raises(
        ValueError, match=r"protocols\.p of a hip at matrix 416: .*te_ms.*too short"
    ):
        twin_scanner("hip/osteoarthritis", matrix=416, protocols=protocols)


def test_a_wider_bandwidth_or_a_longer_echo_plays_the_finest_hips():
    for patient, n in (("hip/osteoarthritis", 416), ("hip/labral_tear", 512)):
        for change in ({"dwell_us": 10.0}, {"te_ms": 10}):
            twin_scanner(patient, matrix=n, protocols={"p": GRE | change})


def test_what_the_load_writes_is_not_kept():
    scanner = twin_scanner("brain/healthy")
    assert not scanner._codes and not scanner._full


def test_the_slice_is_that_of_the_block_or_of_the_anatomy():
    assert slice_of(twin_config("brain/healthy"), "brain") == 5.0
    volume = KINDS["volume"]["volume"] | {"slice_mm": 2.5}
    assert slice_of(twin_config("brain/healthy", "volume", volume=volume), "brain") == 2.5
    assert {k for k, row in ITEM_KINDS.items() if row.own_sequence} == {
        "phase_contrast",
        "quantity",
    }
