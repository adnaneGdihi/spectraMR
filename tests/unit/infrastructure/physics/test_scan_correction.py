"""A scan taken apart by movement comes back, and one that is whole stays as it is."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.differentiable_scan import Faults, Readouts, scan_kspace
from spectramr.infrastructure.physics.scan_correction import corrected_scan
from spectramr.infrastructure.physics.scan_fit import MeasuredScan, fit_scans
from spectramr.infrastructure.physics.scan_unknowns import ScanState
from tests.unit.infrastructure.physics._small_scanner import (
    FIELD_T,
    FOV,
    N,
    distance,
    sequence,
    small_slice,
)  # fmt: skip


@pytest.mark.parametrize("moves", [True, False])
def test_the_fitted_movement_is_taken_out(moves):
    gen = torch.Generator().manual_seed(4)
    one, reads = small_slice(1), Readouts.of(sequence("spin_echo"), FIELD_T, FOV / N)
    groups = tuple(torch.arange(N).chunk(2))
    poses = torch.tensor([[0.0, 0.0, 0.0], [6.0, -4.0, 3.0]]) * moves
    clean = scan_kspace(one, reads, matrix=(N, N))
    k = scan_kspace(one, reads, Faults(poses=poses, groups=groups), matrix=(N, N))
    size = float(k.abs().max()) / 300

    def noise(*shape: int) -> torch.Tensor:
        return size * torch.complex(*(torch.randn(shape, generator=gen) for _ in range(2)))

    k = k + noise(*k.shape)
    scan = MeasuredScan(k, reads, size, groups)
    found = fit_scans([scan], one, ["motion"], matrix=(N, N)).states[0]
    out = corrected_scan(scan, found)
    assert out.density.shape == (N, N) and out.kspace.shape == k.shape
    assert out.misfit < 1.5
    if moves:
        assert distance(out.kspace, clean) < 0.3 * distance(k, clean)
    else:
        assert distance(out.kspace, clean) < 0.05


def test_without_the_right_faults_the_data_are_not_explained():
    one, reads = small_slice(1), Readouts.of(sequence("spin_echo"), FIELD_T, FOV / N)
    groups = tuple(torch.arange(N)[g::2] for g in range(2))
    poses = torch.tensor([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0]])
    k = scan_kspace(one, reads, Faults(poses=poses, groups=groups), matrix=(N, N))
    size = float(k.abs().max()) / 300
    scan = MeasuredScan(k, reads, size, groups)
    states = [
        ScanState(one, reads, (N, N), f) for f in (Faults(poses=poses, groups=groups), Faults())
    ]
    right, wrong = (corrected_scan(scan, s).misfit for s in states)
    assert right < 0.2 * wrong
