"""Timing drawn per item beside what reads one protocol table for a whole run."""

from types import SimpleNamespace

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.infrastructure.training.strategies.multi_param_drawn_timing import (
    check_drawn_timing,
)


def _data(draw):
    protocol = {"tr_ms": 500, "te_ms": 20} | ({"draw": {"te_ms": (12, 30)}} if draw else {})
    return SimpleNamespace(
        scanner_twin=ScannerTwinConfigSchema(
            matrix=32,
            patients=["brain/healthy"],
            protocols={"p": protocol},
            protocol_of={"brain": ["p"]},
        )
    )


@pytest.mark.parametrize(
    ("network", "cfg", "message"),
    [
        (SimpleNamespace(reads_protocols=True), SimpleNamespace(), "adc_from_diffusion"),
        (SimpleNamespace(), SimpleNamespace(scan_policy=object()), "scan_policy"),
    ],
)
def test_one_table_for_a_run_is_refused_beside_drawn_timing(network, cfg, message):
    with pytest.raises(ValueError, match=message):
        check_drawn_timing(network, cfg, _data(True))
    check_drawn_timing(network, cfg, _data(False))


def test_drawn_timing_alone_is_served():
    check_drawn_timing(SimpleNamespace(), SimpleNamespace(), _data(True))
    check_drawn_timing(SimpleNamespace(), SimpleNamespace(), SimpleNamespace())
