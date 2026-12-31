"""The floors come from the writer, so what :func:`setting` makes at their edge can be written."""

from __future__ import annotations

import pytest
import torch

from spectramr.config.schemas.data.scanner_twin_protocol import ScannerTwinProtocolSchema
from spectramr.config.schemas.training.scan_settings import ScanFamilySchema
from spectramr.core.seeding import SeedPlan
from spectramr.infrastructure.training.scan_settings import PARAMS, FamilyBox, setting

from ._scan_harness import agent_block, twin_data

pytest.importorskip("spectramr_io.pulseq")

FAMILIES = {
    "spin_echo": {"tr_ms": (50.0, 5000.0), "te_ms": (5.0, 120.0), "b_value": (0.0, 1000.0)},
    "gradient_echo": {"tr_ms": (5.0, 1000.0), "te_ms": (2.0, 30.0), "flip_deg": (5.0, 90.0)},
    "inversion_recovery": {"tr_ms": (100.0, 8000.0), "te_ms": (5.0, 60.0), "ti_ms": (50.0, 2500.0)},
}


@pytest.mark.parametrize("family", list(FAMILIES))
def test_the_shortest_repetition_is_playable_at_every_echo_time(family: str) -> None:
    from spectramr.infrastructure.training.scan_environment import ScanEnvironment
    from spectramr.infrastructure.training.scan_floors import measure_floors

    scanner = ScanEnvironment(
        twin_data(), agent_block(), SeedPlan(master=1), torch.device("cpu")
    ).menu.scanner
    ranges = ScanFamilySchema(**FAMILIES[family])
    floors = measure_floors(scanner, "brain", family, ranges)
    box = FamilyBox(family, ranges, floors, lines=1)
    for te in (0.0, 0.5, 1.0):
        for ti in (0.0, 1.0):
            fractions = dict.fromkeys(PARAMS, 1.0) | {"te_ms": te, "ti_ms": ti, "tr_ms": 0.0}
            values = setting(box, [fractions[p] for p in PARAMS], 1e6, 3.0, None, 3.0)
            assert values is not None
            name = f"edge-{te}-{ti}"
            scanner.config.protocols[name] = ScannerTwinProtocolSchema.model_validate(
                {"family": family, **values}
            )
            scanner.encoded("brain", name, 5.0, 32) if family != "spin_echo" else scanner.sequence(
                "brain", name, 5.0, [16], 32
            )
