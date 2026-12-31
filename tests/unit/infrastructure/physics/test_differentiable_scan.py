"""The differentiable scan against the simulator's sequence engine, and its gradients."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from spectramr_io.pulseq import read_pulseq
from spectramr_io.scanner_errors import Motion
from spectramr_io.scanner_twin import ScannerErrors
from spectramr_io.sequence_library import write_sequence

from spectramr.infrastructure.physics.differentiable_scan import (
    Faults,
    NotPlayableError,
    Readouts,
    refuse_unplayed,
    scan_kspace,
)
from tests.unit.infrastructure.physics._small_scanner import (
    FIELD_T,
    FOV,
    N,
    distance,
    played,
    sequence,
    small_slice,
)  # fmt: skip

FAMILIES = ("spin_echo", "gradient_echo", "fast_spin_echo")


def readouts(family: str):
    seq = sequence(family)
    return seq, Readouts.of(seq, FIELD_T, FOV / N)


def moving(reads: Readouts) -> tuple[ScannerErrors, Faults]:
    """One pose for each excitation, for the engine and for the differentiable scan."""
    shots = (reads.start / float(reads.timing["tr"])).round().long()
    way = torch.linspace(0.0, 1.0, int(shots.max()) + 1)
    poses = torch.stack([3.0 * way, -2.0 * way, 4.0 * way], dim=1)
    still = torch.zeros_like(way)
    motion = Motion(
        torch.stack([poses[:, 0], poses[:, 1], still], 1).numpy(),
        torch.stack([still, still, poses[:, 2]], 1).numpy(),
    )
    return ScannerErrors(motion=motion), Faults(
        poses=poses, groups=tuple((shots == i).nonzero()[:, 0] for i in range(len(poses)))
    )


@pytest.mark.parametrize("family", FAMILIES)
def test_it_agrees_with_the_sequence_engine(family):
    seq, reads = readouts(family)
    one = small_slice()
    cells = one.pd.flatten().nonzero()[:, 0]
    still = scan_kspace(one, reads, matrix=(N, N), cells=cells)
    assert distance(still, played(one, seq, N)) < 5e-3
    torch.testing.assert_close(still, scan_kspace(one, reads, matrix=(N, N)), atol=1e-4, rtol=1e-4)
    late = scan_kspace(one, reads, Faults(delay_us=torch.tensor(6.0)), matrix=(N, N))
    errors = ScannerErrors(gradient_delay_us=(6.0, 0.0, 0.0))
    assert distance(late, played(one, seq, N, errors)) < 5e-3
    assert distance(late, still) > 5e-2
    errors, faults = moving(reads)
    moved = scan_kspace(one, reads, faults, matrix=(N, N))
    assert distance(moved, played(one, seq, N, errors)) < 5e-3
    assert distance(moved, still) > 0.1


def test_a_train_that_turns_its_last_echo_back_agrees_too():
    one, plain = small_slice(), readouts("fast_spin_echo")[1]
    seq = sequence("fast_spin_echo", restore=True, dummies=6)
    reads = Readouts.of(seq, FIELD_T, FOV / N)
    assert plain.timing["restore"] is None and reads.timing["restore"] is not None
    still = scan_kspace(one, reads, matrix=(N, N))
    assert distance(still, played(one, seq, N)) < 5e-3
    assert distance(still, scan_kspace(one, plain, matrix=(N, N))) > 5e-2


def test_every_input_has_the_gradient_of_a_finite_difference():
    _, reads = readouts("spin_echo")
    one = small_slice(1)
    groups = tuple(torch.arange(N).chunk(2))

    def total(v: torch.Tensor) -> torch.Tensor:
        faults = Faults(
            delay_us=v[0], gradient_scale=v[1:3] * 1e-2, drift_hz=v[3] * torch.linspace(0, 1, N),
            poses=torch.stack([0 * v[4:7], v[4:7]]), groups=groups,
        )  # fmt: skip
        body = replace(one, t2_ms=one.t2_ms * (1 + v[7] / 10), b0_hz=one.b0_hz + v[8])
        settings = {"tr": 0.5 + v[9] / 10, "te": 0.03 + v[10] / 1000}
        out = scan_kspace(body, reads.with_settings(**settings), faults, matrix=(N, N))
        return (out * torch.linspace(-1, 1, out.numel()).view_as(out)).real.sum()

    v = torch.full((11,), 0.3, requires_grad=True)
    total(v).backward()
    with torch.no_grad():
        for i in range(len(v)):
            step = torch.zeros(11)
            step[i] = 0.05
            slope = (total(v + step) - total(v - step)) / 0.1
            assert v.grad[i] == pytest.approx(slope.item(), rel=0.05, abs=2e-3), i
            assert v.grad[i].abs() > 0


def test_settings_a_sequence_does_not_have_are_refused():
    _, train = readouts("fast_spin_echo")
    _, echo = readouts("spin_echo")
    with pytest.raises(ValueError, match="order of lines"):
        train.with_settings(te=torch.tensor(0.05))
    with pytest.raises(ValueError, match="no settings"):
        echo.with_settings(ti=torch.tensor(0.05))
    with pytest.raises(ValueError, match="1 poses"):
        scan_kspace(small_slice(1), echo, Faults(poses=torch.zeros(1, 3)), matrix=(N, N))


def test_a_scan_that_reads_before_the_steady_state_is_refused():
    one, voxel = small_slice(1), FOV / N
    cells = one.pd.flatten().nonzero()[:, 0]
    for dummies, refused in ((40, False), (0, True)):
        text = write_sequence(
            "gradient_echo", matrix=(N, N), fov_mm=(FOV, FOV), slice_mm=5.0, tr_ms=100.0,
            te_ms=8.0, flip_deg=40.0, dummies=dummies,
        )  # fmt: skip
        reads = Readouts.of(read_pulseq(text.encode(), ideal_spoiling=True), FIELD_T, voxel)
        if refused:
            with pytest.raises(NotPlayableError, match="steady state"):
                refuse_unplayed(one, reads, cells)
        else:
            refuse_unplayed(one, reads, cells)


def test_a_complex_density_is_scanned_part_by_part():
    _, reads = readouts("spin_echo")
    one = small_slice(1)
    both = scan_kspace(replace(one, pd=one.pd * (1.0 + 2.0j)), reads, matrix=(N, N))
    alone = scan_kspace(one, reads, matrix=(N, N))
    torch.testing.assert_close(both, alone * (1.0 + 2.0j), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("family", ["spin_echo", "gradient_echo"])
def test_the_chemical_shift_moves_with_the_patient(family):
    seq, reads = readouts(family)
    one = small_slice()
    one = replace(one, shift_hz=torch.where(one.t1_ms < 1000.0, -430.0, 0.0))
    errors, faults = moving(reads)
    moved = scan_kspace(one, reads, faults, matrix=(N, N))
    assert distance(moved, played(one, seq, N, errors)) < 5e-3
