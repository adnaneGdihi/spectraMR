"""Each unknown changes the scan as its name says, and 0 changes nothing."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.differentiable_scan import Faults, Readouts, scan_kspace
from spectramr.infrastructure.physics.scan_unknowns import B0_TERMS, UNKNOWNS, ScanState
from tests.unit.infrastructure.physics._small_scanner import (
    FIELD_T,
    FOV,
    N,
    distance,
    sequence,
    small_slice,
)  # fmt: skip


@pytest.mark.parametrize("name", sorted(UNKNOWNS))
def test_zero_changes_nothing_and_its_size_does(name):
    row = UNKNOWNS[name]
    reads = Readouts.of(
        sequence("fast_spin_echo" if name == "ti" else "gradient_echo"), FIELD_T, FOV / N
    )
    state = ScanState(small_slice(1), reads, (N, N), Faults(groups=tuple(torch.arange(N).chunk(2))))
    before = scan_kspace(state.one, state.reads, matrix=(N, N))
    assert len(row.names) == len(row.size) == row.count(1)
    size = torch.tensor(row.size).repeat(row.count(2) // len(row.size))
    for scale, changed in ((0.0, False), (1.0, True)):
        now = row.apply(state, scale * size)
        after = scan_kspace(now.one, now.reads, now.faults, matrix=(N, N))
        assert (distance(after, before) > 1e-3) is changed


def test_the_field_is_the_harmonic_of_the_schema():
    reads = Readouts.of(sequence("gradient_echo"), FIELD_T, FOV / N)
    state = ScanState(small_slice(1), reads, (N, N))
    value = torch.zeros(len(B0_TERMS))
    value[B0_TERMS.index("x")] = 10.0
    change = UNKNOWNS["b0"].apply(state, value).one.b0_hz - state.one.b0_hz
    # 10 Hz at 100 mm along x: 1 Hz per voxel of 10 mm, 0 at the voxel on the isocentre.
    torch.testing.assert_close(change[0], torch.arange(N) - N / 2.0, atol=1e-4, rtol=0)


def test_the_drift_runs_from_the_first_line_to_the_last():
    reads = Readouts.of(sequence("gradient_echo"), FIELD_T, FOV / N)
    lines = reads.part(torch.arange(4, 8))
    for part in (reads, lines):
        state = ScanState(small_slice(1), part, (N, N))
        drift = UNKNOWNS["drift"].apply(state, torch.tensor([10.0, 0.0])).faults.drift_hz
        whole = torch.linspace(0.0, 10.0, N)
        torch.testing.assert_close(drift, whole if part is reads else whole[4:8])
