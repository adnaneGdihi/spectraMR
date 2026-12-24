"""``extract_contrast_from_filename`` and ``CONTRAST_TO_IDX``: the canonical contrast of a slice file."""

from __future__ import annotations

import pytest

from spectramr.data.index.contrasts import CONTRAST_TO_IDX, extract_contrast_from_filename


@pytest.mark.parametrize(
    "filename, expected",
    [
        ("sub-0015_FLAIR_slice084.npy", "FLAIR"),
        ("sub-001_T1w_slice01.npy", "T1w"),
        ("sub-001_T2w_slice10.npy", "T2w"),
        ("sub-001_DWI_slice05.npy", "DWI"),
        ("sub-001_PD_slice03.npy", "PD"),
        ("sub-001_T1_slice01.npy", "T1w"),  # alias
        ("sub-001_T2_slice01.npy", "T2w"),  # alias
        ("sub-001_nocontrast_slice01.npy", "unknown"),
    ],
    ids=["FLAIR", "T1w", "T2w", "DWI", "PD", "T1-alias", "T2-alias", "unknown"],
)
def test_extract_contrast_from_filename(filename: str, expected: str) -> None:
    assert extract_contrast_from_filename(filename) == expected


def test_contrast_to_idx_contains_unknown() -> None:
    assert "unknown" in CONTRAST_TO_IDX


def test_contrast_to_idx_values_are_unique() -> None:
    values = list(CONTRAST_TO_IDX.values())
    assert len(values) == len(set(values)), "Duplicate indices in CONTRAST_TO_IDX"
