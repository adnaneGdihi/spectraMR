"""The acquired phase-encode support survives the coil combination as a batch field.

Synthetic multicoil M4Raw groups on disk with an OFF-CENTRE acquired band (lines 20..217 of
256). After root-sum-of-squares the served k-space has energy on every line, so only the
field published before the combine can still name the acquired lines. The field is an
image so each patch carries the support of the slice it sampled. CPU, no model.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from spectramr.data.acquired_support import (
    ACQUIRED_SUPPORT_KEY,
    acquired_pe_support,
    read_acquired_support,
    support_volume,
)
from spectramr.data.collation.strategies import ImageCollateStrategy
from spectramr.data.plane.datasets.m4raw import M4RawRepetitionDataset
from spectramr.infrastructure.physics.fft_ops import fft2c
from tests.utils import h5_fixture as h5fx

SIZE, SLICES = 256, 2
START, LINES = 20, 198


def _ones(*shape: int) -> torch.Tensor:
    return torch.ones(shape, dtype=torch.uint8)


def _band() -> torch.Tensor:
    band = torch.zeros(SIZE, dtype=torch.bool)
    band[START : START + LINES] = True
    return band


def _multicoil(axis: int, seed: int) -> np.ndarray:
    """``(S, 4, H, W)`` complex k-space, exact zeros off the band along ``axis``."""
    g = torch.Generator().manual_seed(seed)
    shape = (SLICES, 4, SIZE, SIZE)
    kspace = fft2c(torch.complex(torch.randn(shape, generator=g), torch.randn(shape, generator=g)))
    keep = _band().view(1, 1, 1, SIZE) if axis == -1 else _band().view(1, 1, SIZE, 1)
    return (kspace * keep).numpy().astype(np.complex64)


def _group(tmp_path, axis: int) -> list:
    files = []
    for rep in (1, 2):
        path = tmp_path / f"2022_T1{rep:02d}.h5"
        with h5fx.File(str(path), "w") as f:
            f.create_dataset("kspace", data=_multicoil(axis, rep))
        files.append(path)
    return files


def _dataset(files, axis: int | None) -> M4RawRepetitionDataset:
    return M4RawRepetitionDataset(
        h5_files=files,
        single_contrast=True,
        coil_processing_mode="rss",
        target_mode="phase_aligned_mean",
        phase_encode_axis=axis,
    )


@pytest.mark.parametrize("axis", [-1, -2])
def test_the_field_collates_with_the_input_and_folds_like_it(tmp_path, axis: int) -> None:
    ds = _dataset(_group(tmp_path, axis), axis)
    batch = ImageCollateStrategy().collate([ds[0], ds[0]])
    assert batch[ACQUIRED_SUPPORT_KEY].shape == (2, 1, SIZE, SIZE, SLICES)
    rows = read_acquired_support(batch, 2 * SLICES, SIZE, axis)
    assert rows.shape == (2 * SLICES, SIZE) and bool((rows == _band()).all())


def test_no_declared_axis_publishes_no_field(tmp_path) -> None:
    assert ACQUIRED_SUPPORT_KEY not in _dataset(_group(tmp_path, -1), None)[0]


def test_an_all_zero_slice_has_an_empty_support_row() -> None:
    kspace = torch.from_numpy(_multicoil(-1, 0))
    kspace[1] = 0
    support = acquired_pe_support(kspace, -1)
    assert support.shape == (SLICES, SIZE)
    assert torch.equal(support[0], _band()) and not bool(support[1].any())


@pytest.mark.parametrize("axis", [-1, -2])
def test_the_volume_layout_round_trips(axis: int) -> None:
    support = torch.stack([_band(), _band().roll(5)])
    plane = support_volume(support, (SIZE, SIZE), axis)
    assert plane.shape == (1, SIZE, SIZE, 2) and plane.dtype == torch.uint8
    assert torch.equal(
        read_acquired_support({ACQUIRED_SUPPORT_KEY: plane[None]}, 2, SIZE, axis), support
    )


def test_an_undeclared_axis_raises() -> None:
    with pytest.raises(ValueError, match="phase_encode_axis"):
        acquired_pe_support(torch.ones(1, 1, 4, 4), 0)


@pytest.mark.parametrize(
    ("batch", "rows", "match"),
    [
        ({}, 2, "carries no"),
        ({ACQUIRED_SUPPORT_KEY: _ones(2, 1, 8, 8)}, 2, "has 8 lines"),
        ({ACQUIRED_SUPPORT_KEY: _ones(2, 1, SIZE, SIZE)}, 3, "does not describe the 3"),
        ({ACQUIRED_SUPPORT_KEY: torch.ones(2, 1, SIZE, SIZE)}, 2, "torch.float32, not a 0/1"),
        (
            {ACQUIRED_SUPPORT_KEY: torch.full((2, 1, SIZE, SIZE), float("nan"))},
            2,
            "not a 0/1 mask",
        ),
        ({ACQUIRED_SUPPORT_KEY: 2 * _ones(2, 1, SIZE, SIZE)}, 2, "other than 0 and 1"),
    ],
)
def test_the_reader_refuses_a_missing_misaligned_or_non_binary_field(
    batch, rows: int, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        read_acquired_support(batch, rows, SIZE, -1, check_values=True)


#: Mixed-contrast batch: FLAIR keeps 99 lines, T1 98, at different starts; the FLAIR
#: volume's middle slice is all zero, so one row of the batch has an empty support.
_MIXED = {"FLAIR": (11, 99, 1), "T1": (40, 98, None)}
_DEPTH = 3


def _mixed_group(tmp_path, contrast: str) -> list:
    start, lines, zero = _MIXED[contrast]
    keep = torch.zeros(SIZE, dtype=torch.bool)
    keep[start : start + lines] = True
    files = []
    for rep in (1, 2):
        g = torch.Generator().manual_seed({"FLAIR": 1, "T1": 2}[contrast] * 10 + rep)
        shape = (_DEPTH, 4, SIZE, SIZE)
        k = fft2c(torch.complex(torch.randn(shape, generator=g), torch.randn(shape, generator=g)))
        k = k * keep.view(1, 1, 1, SIZE)
        if zero is not None:
            k[zero] = 0
        path = tmp_path / f"2022_{contrast}{rep:02d}.h5"
        with h5fx.File(str(path), "w") as f:
            f.create_dataset("kspace", data=k.numpy().astype(np.complex64))
        files.append(path)
    return files


def _expected_support(contrast: str) -> torch.Tensor:
    start, lines, zero = _MIXED[contrast]
    rows = torch.zeros(_DEPTH, SIZE, dtype=torch.bool)
    rows[:, start : start + lines] = True
    if zero is not None:
        rows[zero] = False
    return rows


def test_differing_supports_fold_subject_major_with_the_rows_the_strategy_scores(tmp_path) -> None:
    """Each folded row's support is its own subject/slice's, in the same order as the input."""
    from spectramr_baselines._batch_rows import row_contrasts, row_identities

    from spectramr.data.batch_types import BatchAdapter
    from spectramr.pipelines.training.validation.staging import _depth_into_batch

    files = _mixed_group(tmp_path, "FLAIR") + _mixed_group(tmp_path, "T1")
    ds = _dataset(files, -1)
    subjects = [ds[i] for i in range(len(ds))]
    assert sorted(s["contrast"] for s in subjects) == ["FLAIR", "T1"]

    batch = BatchAdapter.from_dict(ImageCollateStrategy().collate(subjects))  # ty: ignore[invalid-argument-type]
    folded_input = _depth_into_batch(batch.input, 2)
    rows = folded_input.shape[0]
    assert rows == 2 * _DEPTH
    support = read_acquired_support(batch, rows, SIZE, -1, check_values=True)
    ids = row_identities(batch, rows, 0)
    contrasts = row_contrasts(batch, rows)

    for r in range(rows):
        s, d = divmod(r, _DEPTH)
        subject = subjects[s]
        assert contrasts[r] == subject["contrast"]
        assert ids[r] == f"{subject['file_id']}:{d}"
        assert torch.equal(support[r], _expected_support(subject["contrast"])[d]), f"row {r}"
        assert torch.equal(folded_input[r], subject["input"].data[..., d]), f"input row {r}"
        # The zero slice is the marker: only RSS's epsilon floor is left in its row.
        assert bool(folded_input[r].abs().amax() > 1e-2) == bool(support[r].any()), f"row {r}"
    assert [int(c) for c in support.sum(-1)].count(0) == 1
