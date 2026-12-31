"""The scan time provenance states. SIMULATED."""

import pytest

pytest.importorskip("spectramr_io.sequence_encoding", reason="needs a spectramr_io with sequences")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_timing import played


@pytest.mark.parametrize("family", ["spin_echo", "gradient_echo"])
def test_the_scan_time_counts_averages_and_the_lines_the_protocol_acquires(family):
    timing = {"tr_ms": 100, "te_ms": 20} | ({"dummies": 8, "flip_deg": 20} if family != "spin_echo" else {})  # fmt: skip
    found = {}
    for n, matrix in ((1, None), (4, None), (4, 16)):
        row = {"family": family, "averages": n, "matrix": matrix, **timing}
        config = ScannerTwinConfigSchema(
            matrix=32,
            patients=["brain/healthy"],
            protocols={"p": row},
            protocol_of={"brain": ["p"]},
        )
        scanner = TwinScanner(config)
        seq = scanner.full_sequence("brain", "p", 5.0)[1]
        found[n, matrix] = played(scanner, "brain", "p", 5.0, seq)
    # 32 or 16 lines and 8 dummies of 100 ms.
    assert found[1, None]["scan_time_s"] == pytest.approx(4.0, rel=0.05)
    assert found[4, None]["scan_time_s"] == pytest.approx(4 * found[1, None]["scan_time_s"])
    assert found[4, 16]["scan_time_s"] == pytest.approx(4 * 2.4, rel=0.05)
    assert [f["averages"] for f in found.values()] == [1, 4, 4]
    assert found[1, None]["tr_ms"] == pytest.approx(100.0)


def test_the_scan_time_leaves_out_the_lines_not_acquired():
    row = {"tr_ms": 100, "te_ms": 20, "acquired_lines": 16}
    config = ScannerTwinConfigSchema(
        matrix=32, patients=["brain/healthy"], protocols={"p": row}, protocol_of={"brain": ["p"]}
    )
    scanner = TwinScanner(config)
    found = played(scanner, "brain", "p", 5.0, scanner.full_sequence("brain", "p", 5.0)[1])
    assert found["scan_time_s"] == pytest.approx(2.4, rel=0.05)
