"""A protocol added to the scanner is dropped with every sequence kept of it."""

from __future__ import annotations

import pytest
import torch

from spectramr.config.schemas.data.scanner_twin_protocol import ScannerTwinProtocolSchema
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from tests.unit.data.plane.datasets._twin_items import twin_item, twin_scanner
from tests.unit.infrastructure.training._scan_harness import twin_data

pytest.importorskip("spectramr_io.pulseq")


def test_a_dropped_protocol_leaves_no_sequence_behind() -> None:
    """Every cache keyed by protocol is emptied of it."""
    scanner = TwinScanner(twin_data())
    scanner.add_protocol("extra", ScannerTwinProtocolSchema(tr_ms=1000, te_ms=20))
    scanner.full_sequence("brain", "extra", 5.0)
    assert any(k[1] == "extra" for k in scanner._full)
    scanner.drop_protocol("extra")
    assert "extra" not in scanner.config.protocols
    assert not any(k[1] == "extra" for k in [*scanner._full, *scanner._codes])


@pytest.mark.parametrize("patient", ["brain/healthy", "brain/tumour"])
def test_the_thickness_of_the_config_is_that_of_the_scan(patient) -> None:
    thin = twin_scanner(patient, slice_mm={"brain": 1.2}).render(patient, 3, None, "a")
    plain = twin_scanner(patient).render(patient, 3, None, "a")
    assert (thin.slice_mm, plain.slice_mm) == (1.2, 5.0)
    assert torch.equal(thin.pd, plain.pd)  # a single slice has no extent through the plane


def test_a_thin_slice_is_as_noisy_as_its_voxels_are_small() -> None:
    def noise(slice_mm: float) -> float:
        quiet, loud = (
            twin_item("brain/healthy", slice_mm={"brain": slice_mm}, scanner={"snr0": {"brain": v}})
            for v in (1e9, 1e3)
        )
        return float((loud["input"] - quiet["input"]).abs().mean())

    assert noise(1.25) / noise(5.0) == pytest.approx(4.0, rel=0.15)
