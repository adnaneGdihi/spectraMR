"""The lines of a sequence are matched to the stored ones, each once and all of them."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from spectramr.infrastructure.physics.differentiable_scan import Readouts
from spectramr.infrastructure.physics.scan_lines import match_lines, shot_groups
from tests.unit.infrastructure.physics._small_scanner import FIELD_T, FOV, N, sequence

VOXEL = (FOV / N, FOV / N)


def reads_of(family: str) -> Readouts:
    return Readouts.of(sequence(family), FIELD_T, FOV / N)


def test_only_the_measured_lines_are_taken():
    mask = torch.zeros(N, N)
    mask[[2, 8, 9]] = 1.0
    reads = reads_of("spin_echo")
    lines, rows, columns = match_lines(mask, reads, VOXEL)
    assert sorted(rows.tolist()) == [2, 8, 9] and sorted(columns.tolist()) == list(range(N))
    torch.testing.assert_close(reads.ky[lines] * FOV * 1e-3 + N // 2, rows.to(reads.ky))
    backwards = replace(reads, kx=reads.kx.flip(0))
    assert match_lines(mask, backwards, VOXEL)[2].tolist() == columns.tolist()[::-1]


def test_a_sequence_that_does_not_fit_the_file_is_refused():
    reads, whole = reads_of("spin_echo"), torch.ones(N, N)
    with pytest.raises(ValueError, match="stored ones"):
        match_lines(whole, reads, (FOV / N * 1.3, FOV / N))
    with pytest.raises(ValueError, match="8 of the 16"):
        match_lines(whole, reads.part(torch.arange(8)), VOXEL)
    with pytest.raises(ValueError, match="more than once"):
        match_lines(whole, reads.part(torch.tensor([*range(N), 3])), VOXEL)
    whole[1, 2:] = 0
    with pytest.raises(ValueError, match="in part"):
        match_lines(whole, reads, VOXEL)


def test_lines_of_one_excitation_stay_together():
    reads = reads_of("fast_spin_echo")
    groups = shot_groups(reads, 3)
    assert len(groups) == 3
    assert torch.cat(groups).sort()[0].tolist() == list(range(N))
    starts = [set(reads.start[g].tolist()) for g in groups]
    assert not starts[0] & starts[1] and not starts[1] & starts[2]
    assert len(shot_groups(reads, 99)) == len(reads.start.unique())
    with pytest.raises(ValueError, match="at least 1"):
        shot_groups(reads, 0)
