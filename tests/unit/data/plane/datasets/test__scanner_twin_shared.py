from types import SimpleNamespace
from typing import NamedTuple

from spectramr.data.plane.datasets._scanner_twin_shared import (
    SharedScan,
    shared_scan,
    shared_scans,
)


def _config(name):
    return SimpleNamespace(model_dump_json=lambda: name)


def test_a_scan_is_simulated_once_per_config_and_seeds_inside_the_block_only():
    calls = []

    def simulate():
        calls.append(None)
        return len(calls)

    with shared_scans() as scans:
        first = [shared_scan(_config("a"), (1,), simulate) for _ in range(3)]
        other = shared_scan(_config("b"), (1,), simulate), shared_scan(_config("a"), (2,), simulate)
    assert first == [1, 1, 1] and other == (2, 3) and scans.acquisitions() == []
    assert (
        shared_scan(_config("a"), (1,), simulate),
        shared_scan(_config("a"), (1,), simulate),
    ) == (4, 5)


def test_the_coil_maps_of_kept_scans_are_replaced_and_nothing_else_is():
    class Scan(NamedTuple):
        coils: int

    with shared_scans() as scans:
        shared_scan(_config("a"), ("scan",), lambda: SharedScan(None, 3.0, Scan(2)))
        shared_scan(_config("a"), ("visibility",), lambda: "kept")
        scans.replace_coil_maps(lambda coils: coils * 10)
        served = shared_scan(_config("a"), ("scan",), lambda: None)
        other = shared_scan(_config("a"), ("visibility",), lambda: None)
    assert served.scan.coils == 20 and served.field_t == 3.0 and other == "kept"
    assert scans.acquisitions() == [Scan(20)]
